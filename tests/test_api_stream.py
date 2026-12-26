"""The /chat SSE stream sends "done" before the follow-up suggestions are computed."""

import asyncio
import json
import unittest

import api
from src.chatbot import Source


class FakeBot:
    def __init__(self, sources):
        self.sources = sources
        self.suggest_called = False

    def stream(self, question, history, **kw):
        yield ("Paris ", self.sources, False)
        yield ("[1].", self.sources, False)

    def suggest_followups(self, question, answer, cancelled):
        self.suggest_called = True
        return ["Why Paris?", "What came before?"]


def collect(bot):
    """Run the endpoint; return [(event, suggest_called_when_event_arrived)]."""
    api.app.state.chatbot = bot

    async def go():
        resp = await api.chat(api.ChatRequest(question="Capital of France?", stream=True))
        out = []
        async for chunk in resp.body_iterator:
            out.append((json.loads(chunk.removeprefix("data: ")), bot.suggest_called))
        return out

    return asyncio.run(go())


class SseOrder(unittest.TestCase):
    def tearDown(self):
        api.app.state.chatbot = None

    def test_done_is_sent_before_suggestions_are_computed(self):
        events = collect(FakeBot([Source(text="t", score=0.9, file="f.txt")]))
        types = [e["type"] for e, _ in events]
        self.assertEqual(types, ["delta", "delta", "done", "suggestions"])

        done, called_at_done = events[2]
        self.assertFalse(called_at_done, "suggestions were computed before 'done' was sent")
        self.assertEqual(done["sources"][0]["file"], "f.txt")
        self.assertNotIn("suggestions", done)
        self.assertEqual(events[3][0]["suggestions"], ["Why Paris?", "What came before?"])

    def test_no_suggestions_call_when_nothing_found(self):
        bot = FakeBot([])
        events = collect(bot)
        self.assertEqual(events[-1][0], {"type": "suggestions", "suggestions": []})
        self.assertFalse(bot.suggest_called)


if __name__ == "__main__":
    unittest.main()
