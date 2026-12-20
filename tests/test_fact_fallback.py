import unittest
from documents import Chunk
from cpu_selector import CPUSelector, prefer_named_documents
from answer_quality import grounding_rejection
from fact_fallback import public_facts
from external import public_query

class SelectFirst:
    def select(self,q,c): return 1

class FactTests(unittest.TestCase):
    def article(self,title,text):
        return Chunk("external-"+title,title,"lead",text,title,"external","https://example.org/article")

    def test_expansion_and_comparison(self):
        a=self.article("ABC","ABC (англ. Advanced Binary Channel) — транспортный протокол. ABC, в отличие от XYZ, устанавливает соединение перед отправкой.")
        b=self.article("XYZ","XYZ (англ. Xylophone Yield Zone) — протокол.")
        q="Как расшифровывается ABC и чем он отличается от XYZ?"
        r=CPUSelector(selector=SelectFirst()).answer(q,[b,a])
        self.assertIn("Advanced Binary Channel",r.answer)
        self.assertIn("в отличие от XYZ",r.answer)
        self.assertNotIn("Xylophone Yield Zone",r.answer)
        self.assertEqual(r.grounding_status,"multiple_public_facts_from_sources")
        self.assertEqual(r.chunk_ids,[a.chunk_id])

    def test_public_definition_license_library(self):
        a=self.article("NetBox","NetBox — инструмент построения виртуальных сетей. NetBox распространяется под лицензией MIT. Для шифрования NetBox использует библиотеку LibreSSL.")
        q="Что представляет собой NetBox, по какой лицензии он распространяется и какую библиотеку использует?"
        r=CPUSelector(selector=SelectFirst()).answer(q,[a])
        for term in ["виртуальных сетей","MIT","LibreSSL"]:
            self.assertIn(term,r.answer)
        self.assertEqual(r.grounding_status,"multiple_public_facts_from_sources")

    def test_date_roles_distinct_and_local_not_preferred(self):
        a=self.article("Федеральный закон о тестировании","принят: Государственной думой 10 января 2010 года\nподписан: Президентом 15.01.2010\nвступил в силу: 20 февраля 2010 года\nФедеральный закон № 999-ФЗ о тестировании.")
        local=Chunk("doc-1","doc","p","В регламенте указан Федеральный закон № 999-ФЗ от 15.01.2010.","Тестирование")
        q="Регламент ссылается на закон № 999-ФЗ. Когда он был принят и с какой даты вступил в силу?"
        r=CPUSelector(selector=SelectFirst()).answer(q,[local,a])
        self.assertIn("10 января 2010 года",r.answer)
        self.assertIn("15.01.2010",r.answer)
        self.assertIn("20 февраля 2010 года",r.answer)
        self.assertEqual(r.grounding_status,"multiple_public_facts_from_sources")

    def test_wrong_article_and_missing_fact_no_bundle(self):
        h={"chunk_id":"x","document_id":"x","document_title":"Ботаника","text":"Описание. Ботаника распространяется под лицензией MIT.","source_type":"external"}
        q="Что представляет собой NetBox и по какой лицензии распространяется?"
        facts,missing=public_facts(q,[h],public_query(q))
        self.assertFalse(facts)
        self.assertTrue(missing)

    def test_unknown_second_clause_not_full_bundle(self):
        h={"chunk_id":"x","document_id":"x","document_title":"NetBox","text":"NetBox — инструмент тестирования.","source_type":"external"}
        q="Что такое NetBox и в чем особенность доставки данных?"
        _,missing=public_facts(q,[h],public_query(q))
        self.assertIn("other_requested_fact",missing)

    def test_named_target_priority(self):
        generic={"title":"Управление папками","quote":"Управление папками Windows"}
        target={"title":"Настройка Net Box","quote":"Инструкция"}
        q="Как оформить заявку NetBox и в какую папку скопировать файл?"
        self.assertEqual(prefer_named_documents(q,[generic,target])[0],target)

    def test_rejection_reason(self):
        self.assertEqual(grounding_rejection("Какой срок хранения?", "Срок хранения 99 суток.",
            [{"quote":"Срок хранения 17 суток."}]),"unsupported_number_or_date")
