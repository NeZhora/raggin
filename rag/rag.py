"""Questionnaire import, chunking, local embeddings and SQLite retrieval."""
import hashlib
import http.client
import json
import math
import re
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

MODEL = "text-embedding-embeddinggemma-300m-qat"
DEFAULTS = dict(size=1000, overlap=120, split="natural", batch=8,
                url="http://127.0.0.1:1234/v1")
DB = Path(__file__).resolve().parent / "data" / "rag.sqlite3"


@contextmanager
def database():
    db = sqlite3.connect(DB, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS documents(
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, source TEXT,
                digest TEXT UNIQUE, trimmed INTEGER, settings TEXT, dimension INTEGER,
                indexed_at TEXT);
            CREATE TABLE IF NOT EXISTS answers(
                id INTEGER PRIMARY KEY, doc INTEGER REFERENCES documents ON DELETE CASCADE,
                pos INTEGER, label TEXT, question TEXT, body TEXT, UNIQUE(doc,pos));
            CREATE TABLE IF NOT EXISTS chunks(
                answer INTEGER REFERENCES answers ON DELETE CASCADE, num INTEGER,
                start INTEGER, stop INTEGER, body TEXT, vector BLOB,
                PRIMARY KEY(answer,num));
        """)


def parse(content):
    data = json.loads(content.lstrip("\ufeff"))
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise ValueError("Нужен объект JSON с массивом записей items.")
    questions, answers, trimmed = {}, [], 0
    last_question = ""
    for i, item in enumerate(items):
        label = str(item.get("id", ""))
        if item.get("role") == "user" and item.get("kind") == "question":
            last_question = str(item.get("text", "")).strip()
            questions[label] = last_question
        if item.get("kind") != "answer" or item.get("role") != "assistant":
            continue
        body = item.get("text")
        if not isinstance(body, str) or not body.strip():
            raise ValueError(f"Пустой ответ в items[{i}].")
        body = body.rstrip()
        # Some exports append the rest of the transcript to every answer.
        # Verify the next user text AND the repeated reply before cutting.
        if i + 2 < len(items):
            user, reply = items[i+1:i+3]
            q = str(user.get("text", "")).strip()
            following = str(reply.get("text", "")).strip()
            if (user.get("role") == "user" and reply.get("role") == "assistant"
                    and q and following and body.endswith(following)):
                before = body[:-len(following)]
                cut = before.rfind(q)
                if cut >= 0 and (not before[:cut].strip() or before[cut-1] == "\n"):
                    body = before[:cut].rstrip()
                    trimmed += 1
        if not body.strip() or re.search(r"(?im)^Вопрос\s+\d+[^\n]*.*?^\s*Ответ:\s*$", body, re.S):
            raise ValueError(f"Неясная граница ответа в items[{i}]. Проверьте JSON.")
        answers.append((i, label or str(len(answers)+1),
                        questions.get(label, "" if label else last_question), body))
    if not answers:
        raise ValueError("Нет записей с kind=answer и role=assistant.")
    return str(data.get("source", "")), answers, trimmed


def upload(name, content):
    if not isinstance(name, str) or not name.lower().endswith(".json") or not isinstance(content, str):
        raise ValueError("Выберите файл .json в кодировке UTF-8.")
    source, answers, trimmed = parse(content)
    digest = hashlib.sha256(content.encode()).hexdigest()
    with database() as db:
        cur = db.execute("""INSERT INTO documents(name,source,digest,trimmed)
                          VALUES(?,?,?,?) ON CONFLICT(digest) DO NOTHING""",
                         (name, source, digest, trimmed))
        if not cur.rowcount:
            doc = db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone()[0]
            return dict(id=doc, duplicate=True)
        doc = cur.lastrowid
        db.executemany("INSERT INTO answers(doc,pos,label,question,body) VALUES (?,?,?,?,?)",
                       ((doc, *a) for a in answers))
    return dict(id=doc, duplicate=False)


def documents():
    with database() as db:
        return [dict(row) for row in db.execute("""
            SELECT d.id,name,source,trimmed,settings,dimension,indexed_at,
                   count(DISTINCT a.id) AS answers, count(c.num) AS chunks
            FROM documents d JOIN answers a ON d.id=a.doc
            LEFT JOIN chunks c ON a.id=c.answer GROUP BY d.id ORDER BY d.id DESC""")]


def settings(values):
    cfg = {key: values.get(key, default) for key, default in DEFAULTS.items()}
    for key, low, high in (("size", 32, 4000), ("overlap", 0, 3999), ("batch", 1, 64)):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"{key} — целое число от {low} до {high}.")
    if cfg["overlap"] >= cfg["size"]:
        raise ValueError("Перекрытие должно быть меньше размера чанка.")
    if cfg["split"] not in ("natural", "fixed"):
        raise ValueError("Неизвестный способ разбиения.")
    cfg["url"] = str(cfg["url"]).strip().rstrip("/")
    url = urlsplit(cfg["url"])
    if (url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.username is not None or url.query or url.fragment or url.path not in ("", "/v1")):
        raise ValueError("Укажите локальный HTTP-адрес API, например http://127.0.0.1:1234/v1")
    if not url.port:
        raise ValueError("Укажите порт API.")
    if not url.path:
        cfg["url"] += "/v1"
    return cfg


def spans(body, size, overlap, split):
    """Offsets are in Python Unicode characters. Start fresh for each answer."""
    start = 0
    while start < len(body):
        stop = min(start + size, len(body))
        if stop < len(body) and split == "natural":
            floor = start + max(size * 2 // 3, (size + overlap) // 2)
            for sep in ("\n\n", "\n", ". ", " "):
                at = body.rfind(sep, floor, stop)
                if at >= 0:
                    stop = at + len(sep)
                    break
        if body[start:stop].strip():
            yield start, stop
        if stop == len(body):
            break
        start = stop - overlap


def call_model(url, payload=None):
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=120 if payload else 4)
    try:
        if payload:
            conn.request("POST", "/v1/embeddings", json.dumps(payload).encode(),
                         {"Content-Type": "application/json"})
        else:
            conn.request("GET", "/v1/models")
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise ValueError(f"API модели, HTTP {response.status}. {raw[:350].decode('utf8','replace')}")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise ValueError("API не вернул список data. Проверьте сервер модели.")
        return data
    except (OSError, http.client.HTTPException) as exc:
        raise ValueError(f"Нет связи с {url}. Проверьте сервер LM Studio. {exc}") from exc
    finally:
        conn.close()


def embed(url, texts):
    result = call_model(url, {"model": MODEL, "input": texts})
    if result.get("model", MODEL) != MODEL:
        raise ValueError("Сервер использовал другую модель. Проверьте выбор модели.")
    rows = result["data"]
    if len(rows) != len(texts) or sorted(r.get("index", -1) for r in rows) != list(range(len(texts))):
        raise ValueError("Неполный пакет эмбеддингов. Уменьшите размер пакета.")
    vectors = []
    for row in sorted(rows, key=lambda r: r["index"]):
        vec = row["embedding"]
        norm = math.hypot(*vec)
        if not norm or not math.isfinite(norm):
            raise ValueError("Модель вернула некорректный вектор.")
        vectors.append([v / norm for v in vec])
    return vectors


def index_document(doc, cfg, report):
    with database() as db:
        answers = db.execute("SELECT id,body FROM answers WHERE doc=? ORDER BY pos", (doc,)).fetchall()
    if not answers:
        raise ValueError("Опросник не найден.")
    chunks = []
    for answer, body in answers:
        for num, (start, stop) in enumerate(spans(body, cfg["size"], cfg["overlap"], cfg["split"]), 1):
            chunks.append((answer, num, start, stop, body[start:stop]))
    report(0, len(chunks))
    packed = []
    for i in range(0, len(chunks), cfg["batch"]):
        batch = chunks[i:i+cfg["batch"]]
        vectors = embed(cfg["url"], [c[-1] for c in batch])
        for vector in vectors:
            blob = struct.pack(f"<{len(vector)}f", *vector)
            if packed and len(blob) != len(packed[0]):
                raise ValueError("Размерность векторов изменилась во время индексации.")
            packed.append(blob)
        report(len(packed), len(chunks))
    # Replace a document only after all batches have succeeded.
    with database() as db:
        db.execute("DELETE FROM chunks WHERE answer IN (SELECT id FROM answers WHERE doc=?)", (doc,))
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?)",
                       ((*c, v) for c, v in zip(chunks, packed)))
        db.execute("""UPDATE documents SET settings=?, dimension=?, indexed_at=CURRENT_TIMESTAMP
                      WHERE id=?""", (json.dumps(dict(cfg, model=MODEL)), len(packed[0])//4, doc))


def search(query="", mode="words", doc=0, page=1, limit=12, url=DEFAULTS["url"]):
    query = query.strip()
    if not (1 <= limit <= 100 and page >= 1 and len(query) <= 2000):
        raise ValueError("Проверьте номер страницы, лимит и длину запроса (до 2000 знаков).")
    if mode not in ("words", "phrase", "semantic"):
        raise ValueError("Неизвестный режим поиска.")
    terms = query.casefold().split() if mode == "words" else [query.casefold()]
    vec = embed(settings({"url": url})["url"], [query])[0] if mode == "semantic" and query else None
    sql = """SELECT d.id AS doc, d.name, a.id AS answer, a.pos, a.label,
                    c.num, c.start, c.stop, c.body"""
    if vec:
        sql += ", c.vector, d.settings"
    sql += """ FROM chunks c JOIN answers a ON c.answer=a.id JOIN documents d ON d.id=a.doc
               WHERE (?=0 OR d.id=?) ORDER BY d.id DESC, a.pos, c.num"""
    matches = []
    with database() as db:
        for row in db.execute(sql, (doc, doc)):
            if vec:
                blob = row["vector"]
                if len(blob) != len(vec)*4 or json.loads(row["settings"])["model"] != MODEL:
                    raise ValueError("Индекс несовместим с моделью. Повторите векторизацию.")
                other = struct.unpack(f"<{len(vec)}f", blob)
                score = sum(x*y for x, y in zip(vec, other))
            else:
                folded = row["body"].casefold()
                if not all(t in folded for t in terms):
                    continue
                score = None
            item = dict(row)
            item.pop("vector", None)
            item.pop("settings", None)
            matches.append(dict(item, score=score))
    if vec:
        matches.sort(key=lambda r: -r["score"])
    start = (page-1)*limit
    return dict(total=len(matches), items=matches[start:start+limit])


def get_answer(answer):
    with database() as db:
        row = db.execute("""SELECT d.name,d.source,a.* FROM answers a
                            JOIN documents d ON a.doc=d.id WHERE a.id=?""", (answer,)).fetchone()
        if not row:
            raise ValueError("Ответ не найден.")
        return dict(row)
