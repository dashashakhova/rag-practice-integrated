import tempfile
import unittest
from pathlib import Path
import httpx
from docx import Document
from app import create_app, Settings
from answer_view import present


class AnswerViewTests(unittest.IsolatedAsyncioTestCase):
    def test_select_option(self):
        passage = '➢ Далее переходим во вкладку «Сеть» и выбираем в разделе «Предпочтительный\nпротокол» пункт «TCP» и нажимаем кнопку «Сохранить»:\n➢ Если все настроено верно, то внизу приложения должны появиться надписи:'
        view = present('Какой протокол предпочтителен при настройке PhonerLite?', passage,
                       [{'excerpt': passage}], 'cpu_selector')
        self.assertEqual(view['short_answer'], 'Предпочтительный протокол — TCP.')
        self.assertIn('«Сеть»', view['detailed_answer'])
        self.assertNotIn('➢', view['detailed_answer'])

    def test_model_keeps_conditions(self):
        text = 'Допускается до 36 человек. В лимит входят ведущие.'
        view = present('Сколько человек?', text, [], 'llm')
        self.assertEqual(view['short_answer'], 'Допускается до 36 человек.')
        self.assertEqual(view['detailed_answer'], text)

    async def test_real_docx_and_stale_link(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc = Document()
            doc.add_paragraph('Срок хранения талонов составляет 17 суток.')
            path = root / 'Пример 1.docx'
            doc.save(path)
            app = create_app(Settings(data_dir=root, index_dir=root / 'idx'))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                self.assertEqual((await client.post('/index')).json()['documents_indexed'],1)
                result = (await client.post('/ask',json={'question':'Какой срок хранения талонов?'})).json()
                self.assertEqual(result['status'],'answered')
                self.assertIn('17',result['short_answer'])
                source = result['sources'][0]
                self.assertIsNone(source['url'])
                link = source['download_url']
                self.assertEqual((await client.get(link)).content,path.read_bytes())
                self.assertEqual((await client.get('/documents/unknown')).status_code,404)
                path.write_bytes(b'changed')
                self.assertEqual((await client.get(link)).status_code,404)
