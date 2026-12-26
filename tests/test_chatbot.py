"""Regression tests for refusal detection and the short-answer warning.

Runs offline: the LLM, retriever and Wikipedia are replaced by fakes.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from llama_index.core.schema import NodeWithScore, TextNode

from src import chatbot
from src.wikipedia_tool import WikiResult

WARNING = "wasn't specific enough"
WIKI_ANSWER = "From the excerpt: Turing proposed it in 1950 [1]."


class FakeLLM:
    """stream_chat returns the queued replies in order, in small chunks like Ollama."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def stream_chat(self, messages):
        text = self.replies.pop(0)
        return iter(SimpleNamespace(delta=text[i : i + 7]) for i in range(0, len(text), 7))

    def complete(self, prompt):
        return "Turing test"


def run(local_reply):
    """Ask one question with the given local LLM reply; return (text, used_wikipedia)."""
    bot = chatbot.RAGChatbot(index=None, use_wikipedia=True)
    node = NodeWithScore(node=TextNode(text="Some local document text."), score=0.9)
    bot._retriever = SimpleNamespace(retrieve=lambda q: [node])
    bot.wiki_tool = SimpleNamespace(
        search=lambda q: WikiResult(found=True, title="Turing test", summary="excerpt", url="https://en.wikipedia.org/wiki/Turing_test")
    )
    llm = FakeLLM(local_reply, WIKI_ANSWER)
    with mock.patch.object(chatbot, "Settings", SimpleNamespace(llm=llm)):
        parts = list(bot.stream("What is the Turing test?"))
    return "".join(p[0] for p in parts), parts[-1][2]


class RefusalDetection(unittest.TestCase):
    def test_paraphrased_refusal_is_detected(self):
        for text in (
            "The Turing test is not mentioned in the provided context.",
            "The context does not contain information about this.",
            "I cannot find this in the documents.",
            "NOT_FOUND",
        ):
            with self.subTest(text=text):
                self.assertTrue(chatbot._is_refusal(text))

    def test_normal_answers_are_not_refusals(self):
        for text in (
            "Backpropagation alone does not address the vanishing gradient problem [1].",
            "A 404 Not Found error means the server has no such page [1].",
            "Early perceptrons cannot find non-linear boundaries such as XOR [1].",
        ):
            with self.subTest(text=text):
                self.assertFalse(chatbot._is_refusal(text))

    def test_refusal_falls_back_to_wikipedia(self):
        text, used_wiki = run("The Turing test is not mentioned in the provided context.")
        self.assertTrue(used_wiki)
        self.assertIn(WIKI_ANSWER, text)
        self.assertNotIn("not mentioned", text)

    def test_factual_answer_is_kept(self):
        answer = "Backpropagation alone does not address the vanishing gradient problem [1]."
        text, used_wiki = run(answer)
        self.assertFalse(used_wiki)
        self.assertEqual(text, answer)


class ShortAnswerWarning(unittest.TestCase):
    def test_short_valid_answer_gets_no_warning(self):
        for answer in ("1066 [1].", "Yes [1].", "1950 [1][2]"):
            with self.subTest(answer=answer):
                text, used_wiki = run(answer)
                self.assertFalse(used_wiki)
                self.assertEqual(text, answer)

    def test_bare_citation_gets_warning(self):
        for answer in ("[2]", "[1][2].", " "):
            with self.subTest(answer=answer):
                text, _ = run(answer)
                self.assertIn(WARNING, text)


if __name__ == "__main__":
    unittest.main()
