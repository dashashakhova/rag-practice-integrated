import json
import unittest
from pathlib import Path
import httpx
from app import Settings, create_app
from documents import Chunk
from grounding import unsupported_literals
from retrieval import SearchIndex
from generation import generate


class GroundingTests(unittest.IsolatedAsyncioTestCase):
    def test_numeric_formats(self):
        self.assertEqual(unsupported_literals("3 рабочих дня, 6 месяцев, с 12:00 до 15:30; 100000 руб.",
                                             ["3 (трех) рабочих дней; не менее 6-ти месяцев; с 12-00 до 15-30 часов; 100 тыс. руб."]), [])
        self.assertEqual(unsupported_literals("14 календарных дней", ["14 рабочих дней"]), ["day:14:calendar"])
        self.assertEqual(unsupported_literals("Вместимость 99 человек", ["В помещении допускается 12 человек"]), ["people:99"])
        self.assertEqual(unsupported_literals("Вместимость 12 человек.", ["12 человек"]), [])
        self.assertEqual(unsupported_literals("Дата 27.07.2006 года", ["27 июля 2006 года"]), [])
        self.assertEqual(unsupported_literals("до 15:00", ["до 14:00"]), ["clock:15:00"])

    async def test_real_model_response_contract(self):
        chunk = Chunk("C-1", "C", "п. 1", "В помещении допускается 12 человек.", "Вместимость помещения")
        calls = []
        def mock(req):
            calls.append(req)
            payload = json.loads(req.content)
            assert payload["messages"][1]["content"]
            reply = {"status": "answered", "answer": "В помещении допускается 99 человек.", "chunk_ids": ["S1"]}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})
        app = create_app(Settings(llm_base_url="https://llm.invalid/v1", llm_model="test"),
                         llm_transport=httpx.MockTransport(mock))
        app.state.index = SearchIndex(Path("."), [chunk], [])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/ask", json={"question": "Сколько человек допускается в помещении?"})
        result = response.json()
        self.assertEqual(len(calls), 1)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["grounding_status"], "unsupported_literal")
        self.assertEqual(result["sources"], [])
        self.assertEqual(len(result["retrieved"]), 1)

    async def test_supported_number(self):
        chunk = Chunk("C-1", "C", "п. 1", "В помещении допускается 12 человек.")
        reply = {"status": "answered", "answer": "Допускается 12 человек.", "chunk_ids": ["S1"]}
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}))
        a = await generate("Сколько?", [chunk], "https://llm.invalid", "test", "", transport)
        self.assertEqual(a.status, "answered")
        self.assertEqual(a.chunk_ids, ["C-1"])
