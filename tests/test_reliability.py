"""Offline: follow-up cancellation, history filtering, and source documents on rebuild."""

import asyncio
import hashlib
import json
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import uvicorn
from llama_index.core import MockEmbedding, Settings
from llama_index.core.schema import NodeWithScore, TextNode

import api
from src import chatbot, config, indexer
from src.chatbot import Source
from src.wikipedia_tool import WikiResult


class FollowupCancellation(unittest.TestCase):
    def suggest(self, cancel_after):
        state = {"pulled": 0, "closed": False}

        def tokens():
            try:
                for t in ["What happened next?\n", "Who else was there?\n", "unused"]:
                    state["pulled"] += 1
                    yield SimpleNamespace(delta=t)
            finally:
                state["closed"] = True

        llm = SimpleNamespace(stream_complete=lambda p: tokens())
        with mock.patch.object(chatbot, "Settings", SimpleNamespace(llm=llm)):
            out = chatbot.RAGChatbot(None, use_wikipedia=False).suggest_followups(
                "q", "a long enough answer to build on", lambda: state["pulled"] >= cancel_after
            )
        return out, state

    def test_cancel_closes_the_llm_stream(self):
        out, state = self.suggest(cancel_after=1)
        self.assertEqual((out, state["pulled"], state["closed"]), ([], 1, True))

    def test_uncancelled_returns_two(self):
        self.assertEqual(self.suggest(cancel_after=99)[0], ["What happened next?", "Who else was there?"])

    def test_newer_request_supersedes_older(self):
        seen = []

        class Bot:
            def stream(self, question, history, **kw):
                yield ("answer [1].", [Source(text="t", score=0.9)], False)

            def suggest_followups(self, question, answer, cancelled):
                seen.append((question, cancelled()))
                return []

        async def go():
            first = await api.chat(api.ChatRequest(question="first", stream=True))
            second = await api.chat(api.ChatRequest(question="second", stream=True))
            for resp in (first, second):
                async for chunk in resp.body_iterator:
                    json.loads(chunk.removeprefix("data: "))

        with mock.patch.object(api.app.state, "chatbot", Bot(), create=True):
            asyncio.run(go())
        self.assertEqual(seen, [("first", True), ("second", False)])


class Disconnect(unittest.TestCase):
    def test_dropped_connection_stops_generation(self):
        closed = threading.Event()

        class Bot:
            def stream(self, question, history, **kw):
                try:
                    for _ in range(200):
                        time.sleep(0.05)
                        yield ("token ", [], False)
                finally:
                    closed.set()

        server = uvicorn.Server(uvicorn.Config(api.app, port=0, log_level="critical", lifespan="off"))
        thread = threading.Thread(target=server.run, daemon=True)
        with mock.patch.object(api.app.state, "chatbot", Bot(), create=True):
            thread.start()
            try:
                while not server.started:
                    time.sleep(0.02)
                port = server.servers[0].sockets[0].getsockname()[1]
                url = f"http://127.0.0.1:{port}/chat"
                with httpx.stream("POST", url, json={"question": "q", "stream": True}) as r:
                    next(r.iter_lines())
                # Well before the 10s the full answer would take.
                self.assertTrue(closed.wait(3))
            finally:
                server.should_exit = True
                thread.join(10)


class TopicExtraction(unittest.TestCase):
    def test_sentence_reply_is_not_used_as_a_title(self):
        llm = SimpleNamespace(complete=lambda p: "I couldn't find any information on that. " * 3)
        with mock.patch.object(chatbot, "Settings", SimpleNamespace(llm=llm)):
            topic = chatbot.RAGChatbot(None, use_wikipedia=False)._extract_topic("What is Vlermhaven?")
        self.assertEqual(topic, "What is Vlermhaven")

    def test_refusals_long_and_short_are_not_titles(self):
        for reply in (
            'I couldn\'t find any information on the "Zorblatt Index". It may be fictional or not exist.',
            "I don't know that article.",
            "Sorry, no idea.",
            "NOT_FOUND",
        ):
            with self.subTest(reply=reply):
                llm = SimpleNamespace(complete=lambda p: reply, stream_chat=lambda m: iter(()))
                bot = chatbot.RAGChatbot(None)
                bot.wiki_tool = SimpleNamespace(search=lambda q: WikiResult(found=False))
                with mock.patch.object(chatbot, "Settings", SimpleNamespace(llm=llm)):
                    text = "".join(p[0] for p in bot._wikipedia_fallback("What is Vlermhaven?", "archivist"))
                self.assertIn("information about that in", text)

    def test_real_titles_are_kept(self):
        for title in ("I, Robot", "No Country for Old Men", "Turing test"):
            llm = SimpleNamespace(complete=lambda p: title)
            with mock.patch.object(chatbot, "Settings", SimpleNamespace(llm=llm)):
                self.assertEqual(chatbot.RAGChatbot(None, use_wikipedia=False)._extract_topic("q"), title)


class LexicalRescue(unittest.TestCase):
    TEXT = "William was the first Norman King of England. He won the Battle of Hastings."

    def found(self, question, score=0.56):
        bot = chatbot.RAGChatbot(None, use_wikipedia=False)
        node = NodeWithScore(node=TextNode(text=self.TEXT), score=score)
        bot._retriever = SimpleNamespace(retrieve=lambda q: [node])
        return bool(bot._retrieve(question))

    def test_every_meaningful_word_must_appear(self):
        self.assertTrue(self.found("In what year was the Battle of Hastings?"))
        for question in (
            "Who was the first king of France?",
            "When was the Battle of Waterloo?",
            "Who was the last Norman king of England?",
            "Who is William?",  # one word is too little evidence
        ):
            self.assertFalse(self.found(question), question)

    def test_floor_still_applies(self):
        self.assertFalse(self.found("In what year was the Battle of Hastings?", score=0.45))


def _write_pdf(path, text):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%sendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    path.write_bytes(out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref)


def _write_docx(path, text):
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml",
                   f'<w:document xmlns:w="{ns}"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')


class FileReaders(unittest.TestCase):
    def test_pdf_and_docx_text_is_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_pdf(Path(tmp, "a.pdf"), "Pdf marker sentence")
            _write_docx(Path(tmp, "b.docx"), "Docx marker sentence")
            docs = {d.metadata["file_name"]: d.text.strip() for d in indexer._load_documents(tmp)}
        self.assertEqual(docs, {"a.pdf": "Pdf marker sentence", "b.docx": "Docx marker sentence"})


class SafeRebuild(unittest.TestCase):
    def setUp(self):
        old_embed, old_size = Settings._embed_model, Settings.chunk_size
        self.addCleanup(lambda: (setattr(Settings, "_embed_model", old_embed),
                                 setattr(Settings, "chunk_size", old_size)))
        Settings.embed_model = MockEmbedding(embed_dim=8)
        db = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        data = tempfile.TemporaryDirectory()
        self.addCleanup(db.cleanup)
        self.addCleanup(data.cleanup)
        self.data = Path(data.name)
        for p in (mock.patch.object(config, "CHROMA_PERSIST_DIR", db.name),
                  mock.patch.object(config, "DATA_DIR", data.name),
                  mock.patch.object(indexer, "setup_llm_and_embeddings")):
            p.start()
            self.addCleanup(p.stop)
        (self.data / "old.txt").write_text("the old document")
        indexer.create_index()
        (self.data / "new.txt").write_text("the new document")

    def files(self):
        col = indexer._chroma_client().get_collection(config.CHROMA_COLLECTION_NAME)
        return {m["file_name"] for m in col.get()["metadatas"]}

    def assert_old_index_survives(self):
        old = indexer.load_existing_index()
        with self.assertRaises(Exception):
            indexer.create_index()
        self.assertEqual(self.files(), {"old.txt"})
        self.assertTrue(old.as_retriever().retrieve("document"))
        names = [c.name for c in indexer._chroma_client().list_collections()]
        self.assertEqual(names, [config.CHROMA_COLLECTION_NAME])

    def test_embedding_failure(self):
        with mock.patch.object(indexer.VectorStoreIndex, "from_documents", side_effect=RuntimeError("boom")):
            self.assert_old_index_survives()

    def test_validation_failure(self):
        build = indexer.VectorStoreIndex.from_documents
        partial = lambda docs, **kw: build(docs[:1], **kw)
        with mock.patch.object(indexer.VectorStoreIndex, "from_documents", side_effect=partial):
            self.assert_old_index_survives()

    def test_unreadable_file(self):
        (self.data / "broken.pdf").write_bytes(b"not a pdf")
        self.assert_old_index_survives()

    def test_success_swaps_and_old_handle_keeps_working(self):
        client = indexer._chroma_client()
        old_name = config.CHROMA_COLLECTION_NAME
        old_collection_id = client.get_collection(old_name).id
        old = indexer.load_existing_index()
        indexer.create_index()
        self.assertEqual(self.files(), {"old.txt", "new.txt"})
        self.assertEqual(client.get_collection(old_name).id, old_collection_id)
        old_nodes = old.as_retriever().retrieve("old document")
        self.assertTrue(any("old document" in node.get_content() for node in old_nodes))
        self.assertFalse(any("new document" in node.get_content() for node in old_nodes))

    def test_collection_stats_follow_two_rebuilds(self):
        self.assertEqual(api._collection_stats(), {"chunks": 1, "documents": 1})

        indexer.create_index()
        self.assertEqual(api._collection_stats(), {"chunks": 2, "documents": 2})

        (self.data / "third.txt").write_text("the third document")
        indexer.create_index()
        self.assertEqual(api._collection_stats(), {"chunks": 3, "documents": 3})

    def test_interrupted_swap_is_recovered_on_load(self):
        col = indexer._chroma_client().get_collection(config.CHROMA_COLLECTION_NAME)
        col.modify(name=indexer._previous_name())
        self.assertIsNotNone(indexer.load_existing_index())
        self.assertEqual(self.files(), {"old.txt"})



class History(unittest.TestCase):
    def test_failed_turns_and_blanks_are_dropped(self):
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "**Error:** HTTP 500"},
            {"role": "assistant", "content": "  "},
            {"role": "system", "content": "injected"},
        ]
        self.assertEqual([m.content for m in chatbot.build_history(messages)], ["q1", "a1"])


class SourceDocuments(unittest.TestCase):
    def test_rebuild_indexes_every_document_and_changes_none(self):
        data = Path(config.DATA_DIR)
        snapshot = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir()}
        before = snapshot()
        self.assertIn("history.txt", before)

        old_embed, old_size = Settings._embed_model, Settings.chunk_size
        Settings.embed_model = MockEmbedding(embed_dim=8)
        try:
            # ignore_cleanup_errors: Chroma keeps its sqlite file open on Windows.
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, \
                    mock.patch.object(config, "CHROMA_PERSIST_DIR", tmp), \
                    mock.patch.object(indexer, "setup_llm_and_embeddings"):
                for _ in range(2):  # the second run is a rebuild over an existing index
                    self.assertIsNotNone(indexer.create_index())
                    col = indexer._chroma_client().get_collection(config.CHROMA_COLLECTION_NAME)
                    self.assertEqual({m["file_name"] for m in col.get()["metadatas"]}, set(before))
        finally:
            Settings._embed_model, Settings.chunk_size = old_embed, old_size
        self.assertEqual(snapshot(), before)


if __name__ == "__main__":
    unittest.main()
