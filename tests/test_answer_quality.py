import json
import unittest
from pathlib import Path
import httpx

from answer_quality import echo_only, grounded_synthesis
from app import Settings, create_app
from cpu_selector import CPUSelector
from documents import Chunk
from external import public_query
from retrieval import SearchIndex
from quality_audit import assess


class Stub:
    """Transport-independent fake, never represented as a real model run."""
    def __init__(self, fn):
        self.fn = fn
        self.candidates = []
    def synthesize(self, question, candidates):
        self.candidates = candidates
        return self.fn(question,candidates)
    def select(self, question, candidates):
        return 1


class AnswerQualityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.title="Корпоративная подпись MailDesk"
        self.question="Как создать корпоративную подпись именно в почтовом клиенте MailDesk?"
        self.heading=Chunk("X-1","X","заголовок","Корпоративная подпись MailDesk\nКак создать корпоративную подпись MailDesk.",self.title)
        self.body=Chunk("X-2","X","п. 1","1. Необходимо открыть MailDesk;\nПерейти в настройки.\n2.Перейти в параметры учетной записи.\nВ поле текст подписи пропишите свою подпись.",self.title)
        self.echo=Stub(lambda q,c:json.dumps({"status":"answered","answer":self.heading.text,"evidence_ids":[1]},ensure_ascii=False))

    def test_title_echo_excluded(self):
        self.assertTrue(echo_only(self.question,self.heading.text,self.title))
        r=CPUSelector(selector=self.echo).answer(self.question,[self.heading,self.body])
        self.assertEqual(r.status,"answered")
        self.assertEqual(r.grounding_status,"ordered_procedure_from_source")
        self.assertEqual(r.chunk_ids,["X-2"])
        self.assertIn("Перейдите в настройки.",r.answer)
        self.assertIn("подписи",r.answer)
        self.assertNotIn(self.heading.text,r.answer)
        self.assertTrue(all(c["chunk_id"]!="X-1" for c in self.echo.candidates))

    def test_title_only_not_answered(self):
        r=CPUSelector(selector=self.echo).answer(self.question,[self.heading])
        self.assertEqual(r.status,"insufficient_evidence")

    def test_synthesis_uses_several_passages(self):
        one=Chunk("P-1","P","п.1","Срок хранения талонов составляет 17 суток.","Хранение талонов")
        two=Chunk("P-2","P","п.2","Срок хранения талонов исчисляется с момента выдачи.","Хранение талонов")
        q="Какой срок хранения талонов и с какого момента он исчисляется?"
        def synth(question,c):
            ids=[next(i for i,item in enumerate(c,1) if item["chunk_id"]==x) for x in ["P-1","P-2"]]
            return json.dumps({"status":"answered","answer":"Срок хранения талонов составляет 17 суток. Срок исчисляется с момента выдачи.","evidence_ids":ids},ensure_ascii=False)
        r=CPUSelector(selector=Stub(synth)).answer(q,[one,two])
        self.assertEqual(r.grounding_status,"synthesized_literal_checks_passed")
        self.assertEqual(set(r.chunk_ids),{"P-1","P-2"})
        self.assertIn("с момента выдачи",r.answer)

    def test_unsupported_number_falls_back(self):
        p=Chunk("P-1","P","п.1","Срок хранения талонов составляет 17 суток.","Хранение талонов")
        stub=Stub(lambda q,c:json.dumps({"status":"answered","answer":"Срок хранения талонов составляет 99 суток.","evidence_ids":[1]},ensure_ascii=False))
        r=CPUSelector(selector=stub).answer("Какой срок хранения талонов?",[p])
        self.assertEqual(r.grounding_status,"exact_excerpt")
        self.assertNotIn("99",r.answer)

    def test_invalid_ref_falls_back(self):
        p=Chunk("P-1","P","п.1","Срок хранения талонов составляет 17 суток.","Хранение талонов")
        stub=Stub(lambda q,c:json.dumps({"status":"answered","answer":p.text,"evidence_ids":[99]},ensure_ascii=False))
        self.assertEqual(CPUSelector(selector=stub).answer("Какой срок хранения талонов?",[p]).grounding_status,"exact_excerpt")

    async def test_corporate_procedure_keeps_local_sources(self):
        calls=[]
        def wiki(request):
            calls.append(request)
            return httpx.Response(200,json={"query":{"pages":[]}})
        app=create_app(Settings(llm_backend="cpu_selector",external_enabled=True),external_transport=httpx.MockTransport(wiki))
        app.state.index=SearchIndex(Path("."),[self.heading,self.body],[])
        app.state.cpu_selector=CPUSelector(selector=self.echo)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            r=(await client.post("/ask",json={"question":self.question,"mode":"local_plus_external"})).json()
            self.assertEqual(r["status"],"answered")
            self.assertEqual(r["external_source"]["used"],False)
            self.assertFalse(calls)
            self.assertIn("Пере",r["detailed_answer"])
            self.assertEqual(r["sources"][0]["quote"],self.body.text)

    def test_public_query_keeps_real_context(self):
        self.assertEqual(public_query(self.question),())
        self.assertEqual(public_query("Что такое Thunderbird как почтовый клиент?"),("Thunderbird почтовый клиент",))
        self.assertEqual(public_query("Чем отличается TCP от UDP?"),("TCP","UDP"))

    def test_automatic_audit_flags_echo(self):
        row={"id":"Q","status":"answered","answer":"Корпоративная подпись MailDesk. Как создать корпоративную подпись MailDesk.","sources":[]}
        report=assess([{"id":"Q","question":"Как создать корпоративную подпись MailDesk?","reference_answer":"Открыть настройки и заполнить поле подписи.","expected_status":"answered"}],[row])
        self.assertEqual(report["flag_counts"]["no_citation"],1)
        self.assertEqual(report["flag_counts"]["question_echo_or_metadata"],1)
