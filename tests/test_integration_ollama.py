"""End to end with the configured Ollama model, real embeddings and real Wikipedia.

Opt in:  RUN_OLLAMA_TESTS=1 python -m unittest tests.test_integration_ollama -v
Needs Ollama and network access. Uses a temporary index; data/ is only read.
"""

import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import httpx
import uvicorn
from llama_index.core import Settings

import api
from src import config, indexer

PORT = int(os.getenv("TEST_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"


def setUpModule():
    if os.getenv("RUN_OLLAMA_TESTS") != "1":
        raise unittest.SkipTest("NOT RUN: set RUN_OLLAMA_TESTS=1 to test against a real model")
    try:
        tags = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5).json()
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama unavailable at {config.OLLAMA_BASE_URL}: {e}")
    if config.OLLAMA_MODEL not in [m["name"] for m in tags["models"]]:
        raise RuntimeError(f"Ollama is up but model {config.OLLAMA_MODEL!r} is not pulled")

    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    patch = mock.patch.object(config, "CHROMA_PERSIST_DIR", tmp.name)
    patch.start()
    unittest.addModuleCleanup(tmp.cleanup)
    unittest.addModuleCleanup(patch.stop)
    assert indexer.create_index() is not None, "no documents in data/"

    server = uvicorn.Server(uvicorn.Config(api.app, port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    unittest.addModuleCleanup(lambda: (setattr(server, "should_exit", True), thread.join(10)))
    deadline = time.time() + 60
    while not server.started:
        assert thread.is_alive() and time.time() < deadline, "server did not start"
        time.sleep(0.1)


def events(question, history=()):
    body = {"question": question, "history": list(history), "stream": True}
    with httpx.stream("POST", f"{URL}/chat", json=body, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data: "):
                yield json.loads(line[6:])


def ask(question, history=()):
    start = time.time()
    text, out = "", {}
    for e in events(question, history):
        assert e["type"] != "error", e
        if e["type"] == "delta":
            text += e["text"]
        elif e["type"] == "done":
            out.update(e, seconds=time.time() - start)
        else:
            out["suggestions"] = e["suggestions"]
    out["text"] = text
    print(f"\n  Q: {question}\n  A ({out['seconds']:.1f}s): {text!r}"
          f"\n  sources: {[s['file'] for s in out['sources']]}  follow-ups: {out['suggestions']}")
    return out


class RealModel(unittest.TestCase):
    def test_local_answer_with_attribution_and_followups(self):
        r = ask("Who was the first Norman King of England?")
        self.assertIn("William", r["text"])
        self.assertFalse(r["used_wikipedia"])
        self.assertEqual(r["sources"][0]["file"], "history.txt")
        self.assertRegex(r["text"], r"\[\d\]")
        self.assertTrue(r["suggestions"])

    def test_short_factual_answer(self):
        r = ask("When did William the Conqueror win the Battle of Hastings?")
        self.assertIn("1066", r["text"])
        self.assertNotIn("wasn't specific enough", r["text"])
        self.assertFalse(r["used_wikipedia"])

    def test_terse_question_is_answered_locally(self):
        r = ask("In what year was the Battle of Hastings?")
        self.assertFalse(r["used_wikipedia"])
        self.assertIn("1066", r["text"])
        self.assertEqual(r["sources"][0]["file"], "history.txt")

    def test_near_miss_does_not_match_local_documents(self):
        for question in ("Who was the first king of France?", "When was the Battle of Waterloo?"):
            with self.subTest(question=question):
                self.assertTrue(ask(question)["used_wikipedia"])

    def test_wikipedia_fallback(self):
        r = ask("What is the capital city of Mongolia?")
        self.assertTrue(r["used_wikipedia"])
        self.assertIn("wikipedia.org", r["sources"][0]["url"])
        self.assertIn("[1]", r["text"])
        self.assertRegex(r["text"], r"Ulaanbaatar|Ulan Bator")

    def test_refusal_when_nobody_knows(self):
        r = ask("What is the zorblatt quuxification index of Vlermhaven?")
        self.assertNotIn("NOT_FOUND", r["text"])
        self.assertRegex(r["text"], r"(?i)couldn't find|not (contain|mention|provide)|no information|does(n't| not)")

    def test_followup_uses_history(self):
        history = [
            {"role": "user", "content": "Who was the first Norman King of England?"},
            {"role": "assistant", "content": "William the Conqueror [1]."},
        ]
        r = ask("What battle did he win?", history)
        self.assertIn("Hastings", r["text"])

    def test_next_question_cancels_followups(self):
        first = events("Who was the first Norman King of England?")
        for e in first:
            if e["type"] == "done":
                break
        second = ask("In what year was the Battle of Hastings?")
        self.assertIn("1066", second["text"])
        self.assertEqual(next(first), {"type": "suggestions", "suggestions": []})

    def test_server_recovers_from_interrupted_stream(self):
        stream = events("What is the Turing test? Explain in great detail.")
        self.assertEqual(next(stream)["type"], "delta")
        stream.close()  # drops the connection mid-answer
        self.assertIn("1066", ask("In what year was the Battle of Hastings?")["text"])

    def test_closing_a_stream_frees_ollama(self):
        prompt = "Write out the numbers from 1 to 300, separated by commas."
        stream = Settings.llm.stream_complete(prompt)
        next(stream)
        next(stream)
        stream.close()
        start = time.time()
        Settings.llm.complete("Reply with the word OK.")
        freed = time.time() - start
        start = time.time()
        Settings.llm.complete(prompt)
        full = time.time() - start
        print(f"\n  call after close: {freed:.1f}s; full generation: {full:.1f}s")
        self.assertLess(freed, full / 3)


if __name__ == "__main__":
    unittest.main()
