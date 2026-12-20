import unittest
from pathlib import Path
import httpx
from app import Settings, create_app
from cpu_selector import CPUSelector, MODEL_ID, REVISION
from documents import Chunk
from retrieval import SearchIndex


class SelectFirst:
    def __init__(self):
        self.calls = 0

    def select(self, question, candidates):
        self.calls += 1
        return 1


class SelectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_cpu_api_and_exact_excerpt(self):
        chunk = Chunk("C-1", "C", "п. 1", "Срок хранения талонов составляет 17 суток.", "Талоны")
        selector = SelectFirst()
        app = create_app(Settings(llm_backend="cpu_selector"))
        app.state.index = SearchIndex(Path("."), [chunk], [])
        app.state.cpu_selector = CPUSelector(selector=selector)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            health = (await client.get("/health")).json()
            self.assertEqual(health["model"], MODEL_ID)
            self.assertEqual(health["model_revision"], REVISION)
            self.assertTrue(health["model_ready"])
            result = (await client.post("/ask", json={"question": "Какой срок хранения талонов?"})).json()
            self.assertEqual(result["status"], "answered")
            self.assertIn(result["answer"], chunk.text)
            self.assertEqual(result["sources"][0]["doc_id"], "C")
            self.assertEqual(result["grounding_status"], "exact_excerpt")
            negative = (await client.post("/ask", json={"question": "Какой серийный номер холодильника?"})).json()
            self.assertEqual(negative["status"], "insufficient_evidence")
        self.assertEqual(selector.calls, 1)

    async def test_cpu_unavailable_is_technical_error(self):
        chunk = Chunk("C-1", "C", "п. 1", "Срок хранения талонов составляет 17 суток.", "Талоны")
        app = create_app(Settings(llm_backend="cpu_selector"))
        app.state.index = SearchIndex(Path("."), [chunk], [])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/ask", json={"question": "Какой срок хранения талонов?"})
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["status"], "error")
            self.assertTrue(r.json()["retrieved"])
