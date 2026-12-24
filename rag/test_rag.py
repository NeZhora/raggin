import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag
import strategy

SAMPLE = Path(__file__).resolve().parents[1] / "oprosnik.json"


def document(first, second):
    return json.dumps({"items": [
        dict(role="user", kind="introduction", text="Введение"),
        dict(role="user", kind="question", id="1", text="Первый вопрос"),
        dict(role="assistant", kind="answer", id="1", text=first),
        dict(role="user", kind="question", id="6а", text="Второй вопрос"),
        dict(role="assistant", kind="answer", id="6а", text=second),
        dict(role="user", kind="answer", text="Чужая запись"),
        dict(role="assistant", kind="rules", text="Правила")
    ]}, ensure_ascii=False)


class Tests(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(dir=Path(__file__).parent, delete=False) as tmp:
            filename = Path(tmp.name)
        self.addCleanup(filename.unlink)
        db = patch.object(rag, "DB", filename)
        db.start()
        self.addCleanup(db.stop)
        rag.init()

    def test_boundaries(self):
        body = "Карты и игроки.\n\n" * 25 + "🎲 Конец"
        for mode in ("natural", "fixed"):
            for overlap in (0, 10, 31):
                spans = list(rag.spans(body, 32, overlap, mode))
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], len(body))
                for i, (start, stop) in enumerate(spans):
                    self.assertTrue(0 < stop-start <= 32)
                    if i:
                        self.assertEqual(spans[i-1][1]-start, overlap)

    def test_parse(self):
        clean = "Свой ответ.\n\nОтвет: 42"
        second = "Только второй."
        repeated = clean + "\n\nВторой вопрос\n\nДополнение\n\nОтвет:\n\n" + second
        for first, count in [(clean, 0), (repeated, 1)]:
            _, answers, trimmed = rag.parse(document(first, second))
            self.assertEqual(trimmed, count)
            self.assertEqual(answers, [(2, "1", "Первый вопрос", clean),
                                       (4, "6а", "Второй вопрос", second)])
        with self.assertRaises(ValueError):
            rag.parse('{"items":[]}')

    def test_config(self):
        for values in [dict(size=100, overlap=100), dict(batch=0), dict(url="http://example.com:80"),
                       dict(url="http://127.0.0.1:1234@elsewhere:1234")]:
            with self.assertRaises(ValueError):
                rag.settings(values)

    def test_vector_order(self):
        data = [{"index":1,"embedding":[0,3]}, {"index":0,"embedding":[2,0]}]
        with patch.object(rag, "call_model", return_value={"data":data}):
            self.assertEqual(rag.embed("", ["a", "b"]), [[1,0], [0,1]])
            with self.assertRaises(ValueError):
                rag.embed("", ["a"])

    def test_two_files(self):
        text = document("Альфа 42 " * 10, "Бета 🎲")
        doc = rag.upload("x.json", text)["id"]
        self.assertTrue(rag.upload("x.json", text)["duplicate"])
        other = rag.upload("x.json", document("Другое", "Бета"))["id"]
        cfg = rag.settings(dict(size=40, overlap=10, batch=2, split="fixed"))
        sent = []

        def mock(url, texts):
            sent.extend(texts)
            return [[0,1] if "Бета" in t else [1,0] for t in texts]

        with patch.object(rag, "embed", mock):
            for i in [doc, other]:
                rag.index_document(i, cfg, lambda *_: None)
            self.assertEqual(sent, [("Альфа 42 " * 10).rstrip()[i:i+40] for i in [0,30,60]]
                             + ["Бета 🎲", "Другое", "Бета"])
            self.assertEqual(rag.search("Бета", "semantic", doc, limit=1)["items"][0]["label"], "6а")
            self.assertEqual(rag.search("Бета", "semantic", doc, min_similarity=1)["total"], 1)
            self.assertEqual(rag.search("Бета", "semantic", doc, min_similarity=0)["total"], 4)
        self.assertEqual(rag.search("бЕтА")["total"], 2)
        self.assertEqual(rag.search("42 АЛЬФА", doc=doc)["total"], 3)
        self.assertEqual(rag.search("Альфа 42", mode="phrase", doc=other)["total"], 0)
        self.assertEqual(rag.search("вопрос")["total"], 0)
        hit = rag.search("Бета", doc=doc)["items"][0]
        self.assertEqual(rag.get_answer(hit["answer"])["body"], "Бета 🎲")
        before = rag.search()
        with patch.object(rag, "embed", side_effect=[[[1,0],[1,0]], ValueError("test")]):
            with self.assertRaises(ValueError):
                rag.index_document(doc, cfg, lambda *_: None)
        self.assertEqual(before, rag.search())

    @unittest.skipUnless(SAMPLE.exists(), "Original example not present")
    def test_real_export(self):
        content = SAMPLE.read_text(encoding="utf-8-sig")
        items = json.loads(content)["items"]
        _, answers, count = rag.parse(content)
        self.assertEqual((len(answers), count), (33, 31))
        expected = []
        for i, label, question, text in answers:
            item = items[i]
            self.assertEqual((item["role"], item["kind"], item["id"]), ("assistant", "answer", label))
            self.assertEqual(question, items[i-1]["text"])
            raw = item["text"]
            if i+1 < len(items):
                raw = raw.split(items[i+1]["text"], 1)[0]
            self.assertEqual(text, raw.rstrip())
            expected.append(text)
        self.assertEqual(sum(map(len, expected)), 75293)
        doc = rag.upload(SAMPLE.name, content)["id"]
        with patch.object(rag, "embed", lambda url, texts: [[1,0] for t in texts]):
            rag.index_document(doc, rag.DEFAULTS, lambda *_: None)
        verify_chunks(self, items)

    def test_absolute_threshold_and_mixed_answer(self):
        scores = dict(best_response=.57, nash=.11, pareto=.06)
        self.assertEqual(rag.distribute(scores, .6)["undefined"], 1)
        scores.update(nash=.6, pareto=.8)
        weights = rag.distribute(scores, .6)
        self.assertEqual(weights["best_response"], 0)
        self.assertAlmostEqual(weights["nash"], 3/7)
        self.assertAlmostEqual(weights["pareto"], 4/7)
        self.assertEqual(weights["undefined"], 0)
        self.assertEqual(rag.distribute(scores, .81)["undefined"], 1)

    def test_strategy_abstains_on_missing_or_conflicting_evidence(self):
        lines = strategy.passages("Он кладёт 2.\nЯ кладу 5.\nПросто упомяну Нэша.")
        raw = dict(equal=1, different=2, opponent=0, response=2, check=999, nash=3)
        result = strategy.decide(lines, raw)
        self.assertEqual(result, dict(symmetry="neutral", reasoning="neutral", evidence={}))
        raw.update(equal=0, opponent=1)
        result = strategy.decide(lines, raw)
        self.assertEqual(result["symmetry"], "different")
        self.assertEqual(result["reasoning"], "response")
        self.assertEqual(result["evidence"]["response"]["text"], "Я кладу 5.")

    def test_strategy_results_are_atomic_and_independent_of_chunks(self):
        doc = rag.upload("game.json", document("Оба кладут по 4.", "Нет сведений."))["id"]
        neutral = dict(symmetry="neutral", reasoning="neutral", evidence={})
        with patch.object(strategy, "assess", return_value=neutral):
            rag.analyze_strategies(doc, "", "test", lambda *_: None)
        before = rag.strategy_table(doc)
        self.assertEqual(before["answers"][1]["result"], neutral)
        with patch.object(strategy, "assess", side_effect=[{}, ValueError("error")]):
            with self.assertRaises(ValueError):
                rag.analyze_strategies(doc, "", "other", lambda *_: None)
        self.assertEqual(before, rag.strategy_table(doc))

    def test_strategy_comparison_is_not_a_nash_derivation(self):
        text = "Для сравнения, Нэш даёт 32 очка.\nИтог: я кладу 6, второй кладёт 0."
        raw = dict(equal=0, different=0, opponent=0, response=0, check=1, nash=1)
        result = strategy.verify(text, strategy.decide(strategy.passages(text), raw))
        self.assertEqual((result["symmetry"], result["reasoning"]), ("different", "neutral"))
        text = "Оба кладут по 4. Никому не выгодно отклоняться в одностороннем порядке."
        raw.update(equal=1)
        result = strategy.verify(text, strategy.decide(strategy.passages(text), raw))
        self.assertEqual((result["symmetry"], result["reasoning"]), ("equal", "nash"))

    def test_basis_overlap_and_reindex(self):
        doc = rag.upload("test.json", document("А" * 32 + "Б" * 16, "В"))["id"]
        cfg = rag.settings(dict(size=32, overlap=8, split="fixed"))
        prototypes = dict(best_response=[[1,0,0]], nash=[[0,1,0]], pareto=[[0,0,1]])
        self.assertIsNone(rag.classification(doc)["answers"][0]["basis"])
        with patch.object(rag, "embed", return_value=[[1,0,0], [0,1,0], [0,0,1]]):
            rag.index_document(doc, cfg, lambda *_: None)
            rag.classify_document(doc, cfg["url"], lambda *_: None, prototypes, threshold=.7)
            first, second = rag.classification(doc)["answers"]
            self.assertAlmostEqual(first["basis"]["best_response"], 28/48)
            self.assertAlmostEqual(first["basis"]["nash"], 20/48)
            self.assertEqual(second["basis"]["pareto"], 1)
            self.assertEqual(rag.search("В")["items"][0]["basis"]["pareto"], 1)
            rag.index_document(doc, cfg, lambda *_: None)
        self.assertIsNone(rag.classification(doc)["answers"][0]["basis"])


def verify_chunks(test, items):
    with rag.database() as db:
        rows = db.execute("""SELECT a.pos,a.body,c.start,c.stop,c.body,c.vector,d.dimension
                             FROM chunks c JOIN answers a ON a.id=c.answer
                             JOIN documents d ON a.doc=d.id WHERE d.name='oprosnik.json'
                             ORDER BY a.pos,c.num""").fetchall()
    test.assertEqual(len(rows), 101)
    test.assertEqual(len(set(r[0] for r in rows)), 33)
    for pos, full, start, stop, body, vector, dimension in rows:
        original = items[pos]["text"]
        if pos+1 < len(items):
            original = original.split(items[pos+1]["text"], 1)[0]
        test.assertEqual(original.rstrip(), full)
        test.assertEqual(body, original[start:stop])
        test.assertTrue(0 <= start < stop <= len(full))
        test.assertAlmostEqual(math.hypot(*struct.unpack(f"<{dimension}f", vector)), 1, places=6)


if __name__ == "__main__":
    unittest.main()
