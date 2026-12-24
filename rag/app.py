"""Local web UI. Start with python app.py or python3 app.py."""
import argparse
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rag
import strategy

WEB = Path(__file__).resolve().parent / "web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
job_lock = threading.Lock()
job = dict(running=False)


def run_job(docs, cfg, operation):
    prototypes = None
    try:
        for n, doc in enumerate(docs, 1):
            def report(done, total):
                with job_lock:
                    job.update(name=doc["name"], current=n, done=done, total=total)
            try:
                if operation == "strategies":
                    prototypes = rag.analyze_strategies(doc["id"], cfg["url"], report,
                                                        cfg["threshold"], cfg["min_gap"], prototypes)
                elif operation == "classify":
                    prototypes = rag.classify_document(doc["id"], cfg["url"], report, prototypes,
                                                       cfg["threshold"])
                else:
                    rag.index_document(doc["id"], cfg, report)
            except Exception as exc:
                traceback.print_exc()
                with job_lock:
                    job["errors"].append(f'{doc["name"]} — {exc}')
    finally:
        with job_lock:
            job["running"] = False


def api(path, body):
    if path == "/api/state":
        with job_lock:
            state = {**job, "errors": list(job.get("errors", []))}
        return dict(documents=rag.documents(), job=state, model=rag.MODEL, defaults=rag.DEFAULTS,
                    basis_threshold=rag.BASIS_THRESHOLD, strategy_threshold=strategy.THRESHOLD,
                    strategy_gap=strategy.MIN_GAP)
    if path == "/api/model":
        cfg = rag.settings(body)
        return dict(online=any(m.get("id") == rag.MODEL for m in rag.call_model(cfg["url"])["data"]))
    if path == "/api/upload":
        return rag.upload(body.get("name"), body.get("content"))
    if path == "/api/classification":
        return rag.classification(int(body["doc"]))
    if path == "/api/strategy-table":
        return rag.strategy_table(int(body["doc"]))
    if path in ("/api/index", "/api/classify", "/api/strategies"):
        operation = path.rsplit("/", 1)[1]
        cfg = rag.settings(body)
        if operation == "strategies":
            cfg["threshold"] = rag.check_threshold(body.get("threshold", strategy.THRESHOLD), 0, 1)
            cfg["min_gap"] = rag.check_threshold(body.get("min_gap", strategy.MIN_GAP), 0, 2)
        if operation == "classify":
            cfg["threshold"] = rag.check_threshold(body.get("threshold", rag.BASIS_THRESHOLD), 0, 1)
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
            raise ValueError("Выберите опросники.")
        docs = [d for d in rag.documents() if d["id"] in ids]
        if len(docs) != len(ids):
            raise ValueError("Обновите список опросников.")
        if operation == "classify" and any(not d["chunks"] for d in docs):
            raise ValueError("Сначала векторизуйте выбранные опросники.")
        with job_lock:
            if job["running"]:
                raise ValueError("Дождитесь завершения текущей обработки.")
            job.clear()
            job.update(running=True, operation=operation, count=len(docs), errors=[], current=1,
                       name=docs[0]["name"], done=0, total=0)
            threading.Thread(target=run_job, args=(docs, cfg, operation), daemon=True).start()
        return dict(started=True)
    if path == "/api/search":
        return rag.search(str(body.get("query", "")), body.get("mode", "words"),
                          int(body.get("doc", 0)), int(body.get("page", 1)),
                          int(body.get("limit", 12)), body.get("url", rag.DEFAULTS["url"]),
                          body.get("min_similarity", -1))
    if path == "/api/answer":
        return rag.get_answer(int(body["answer"]))
    raise ValueError("Неизвестный запрос.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        hosts = (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin", "http://" + host) == "http://" + host

    def send(self, data, status=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed() or self.path not in FILES:
            return self.send({"error": "Не найдено"}, 404)
        name, mime = FILES[self.path]
        self.send((WEB / name).read_bytes(), mime=mime)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send({"error": "Требуется локальный JSON-запрос."}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64 * 1024 * 1024:
                raise ValueError("Размер запроса должен быть от 1 байта до 64 МБ.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Ожидается JSON-объект.")
            result = api(self.path, body)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            return self.send({"error": str(exc)}, 400)
        except Exception:
            traceback.print_exc()
            return self.send({"error": "Ошибка сервера. Подробности в терминале."}, 500)
        self.send(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    rag.init()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        sys.exit(f"Порт {args.port} недоступен. Попробуйте --port {args.port+1}. {exc}")
    with server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"{address}   Ctrl+C для остановки", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
