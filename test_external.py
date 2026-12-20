"""Network-free contract tests for the optional public search."""
import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app import Settings, create_app
from documents import Chunk
from generation import generate
from external import WIKIPEDIA_URL, public_query, search_external
from retrieval import SearchIndex


class ExternalTests(unittest.IsolatedAsyncioTestCase):
    def test_questions(self):
        for question, terms in [
            ("Что такое RAG?", ("RAG",)),
            ("Как работает фотосинтез?", ("фотосинтез",)),
            ("Сравни TCP и UDP", ("TCP", "UDP")),
            ("Что такое машинное обучение?", ("машинное обучение",)),
            ("Что такое ISO 9001?", ("ISO 9001",)),
        ]:
            self.assertEqual(public_query(question), terms)
        for q in ["пароль ABC", "Отправь name@example.org", "Кто такой Иван Иванов?",
                  "C-GUEST-001", "IP 192.0.2.11", "Мой телефон +7 111 222 33 44"]:
            self.assertFalse(public_query(q))

    async def test_local_and_public(self):
        calls = []

        def wiki(request):
            calls.append(request)
            return httpx.Response(200, json={"query": {"pages": [{
                "pageid": 3, "title": "Термодинамика", "extract": "Раздел физики.",
                "fullurl": "https://ru.wikipedia.org/wiki/Термодинамика"
            }]}})

        app = create_app(Settings(external_enabled=True), external_transport=httpx.MockTransport(wiki))
        app.state.index = SearchIndex(Path("."), [Chunk("K-1", "K", "пункт", "Текст документа SENSITIVE_LOCAL_ONLY")], [])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await client.post("/ask", json={"question": "Что такое термодинамика?"})
            await client.post("/ask", json={"question": "Логин user@example.org", "mode": "local_plus_external"})
            self.assertFalse(calls)
            r = await client.post("/ask", json={"question": "Что такое термодинамика?", "mode": "local_plus_external"})
            self.assertEqual(r.json()["external_source"], {"used": True, "status": "ok"})
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].url.params["gsrsearch"], "термодинамика")
            self.assertNotIn("SENSITIVE_LOCAL_ONLY", str(calls[0].url))
            self.assertFalse(calls[0].content)

    async def test_failure_modes(self):
        async def slow(request):
            await asyncio.sleep(.3)
            return httpx.Response(200, json={})

        for status, handler in [
            ("timeout", slow),
            ("error", lambda r: httpx.Response(503)),
            ("error", lambda r: httpx.Response(200, text="bad json")),
            ("error", lambda r: httpx.Response(200, json={"error": {}})),
            ("ok", lambda r: httpx.Response(200, json={"batchcomplete": True})),
        ]:
            result, chunks = await search_external(("science",), WIKIPEDIA_URL, .05, httpx.MockTransport(handler))
            self.assertEqual(result, status)
            self.assertFalse(chunks)

    async def test_unsupported_date(self):
        evidence = Chunk("d1", "D", "п. 1", "Документ подписан 27 июля 2006 года.")

        async def answer(date):
            reply = {"status": "answered", "answer": date, "chunk_ids": ["S1"]}
            payload = {"choices": [{"message": {"content": json.dumps(reply)}}]}
            model = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
            return await generate("Когда?", [evidence], "https://llm.invalid", "test", "", model)

        self.assertEqual((await answer("27.07.2006")).status, "answered")
        self.assertEqual((await answer("27.07.2006 и 1.10.2006")).status, "insufficient_evidence")

    async def test_custom_endpoint(self):
        def handler(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            self.assertNotIn("github.com", request.headers["User-Agent"])
            return httpx.Response(500)
        with patch.dict("os.environ", {"WIKIMEDIA_CONTACT": "https://github.com/example"}):
            status, _ = await search_external(("RAG",), "http://127.0.0.1:1", 1, httpx.MockTransport(handler))
            self.assertEqual(status, "error")


if __name__ == "__main__":
    unittest.main()
