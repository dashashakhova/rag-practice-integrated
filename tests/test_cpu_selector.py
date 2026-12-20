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

    async def test_long_query_admits_relevant_excerpt(self):
        chunk = Chunk("X-1", "X", "п. 1", "Регистрационные талоны хранят 17 суток. Срок хранения регистрационных талонов исчисляется с момента выдачи.", "Регламент хранения талонов")
        question = "Какой период времени установлен регламентом для хранения регистрационных талонов и с какого момента он исчисляется?"
        selector = SelectFirst()
        result = CPUSelector(selector=selector).answer(question, [chunk])
        self.assertEqual(selector.calls, 1)
        self.assertEqual(result.status, "answered")
        self.assertIn(result.answer, chunk.text)
        self.assertEqual(result.chunk_ids, [chunk.chunk_id])

    async def test_model_can_refuse_despite_candidate(self):
        class Refuse:
            def select(self, question, candidates):
                self.assert_called = bool(candidates)
                return 0
        selector = Refuse()
        chunk = Chunk("X-1", "X", "п. 1", "Срок хранения талонов составляет 17 суток.", "Талоны")
        result = CPUSelector(selector=selector).answer("Какой срок хранения талонов?", [chunk])
        self.assertTrue(selector.assert_called)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.chunk_ids, [])

    async def test_external_topic_gate(self):
        question = "На рабочем месте используется MQTT. Что означает MQTT и в чем особенность доставки сообщений?"
        chunk = Chunk("ext-1", "wiki-1", "Введение", "MQTT — протокол обмена сообщениями. Он использует модель публикации и подписки для доставки сообщений.", "MQTT", "external", "https://ru.wikipedia.org/wiki/MQTT")
        other = Chunk("ext-2", "wiki-2", "Введение", "Протокол обмена сообщениями. Доставка сообщений осуществляется по сети.", "Сеть", "external", "https://ru.wikipedia.org/wiki/Сеть")
        result = CPUSelector(selector=SelectFirst()).answer(question, [other, chunk])
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.chunk_ids, [chunk.chunk_id])
        self.assertIn(result.answer, chunk.text)
        rejected = CPUSelector(selector=SelectFirst()).answer(question, [other])
        self.assertEqual(rejected.status, "insufficient_evidence")

    async def test_cpu_unavailable_is_technical_error(self):
        chunk = Chunk("C-1", "C", "п. 1", "Срок хранения талонов составляет 17 суток.", "Талоны")
        app = create_app(Settings(llm_backend="cpu_selector"))
        app.state.index = SearchIndex(Path("."), [chunk], [])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/ask", json={"question": "Какой срок хранения талонов?"})
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["status"], "error")
            self.assertTrue(r.json()["retrieved"])
