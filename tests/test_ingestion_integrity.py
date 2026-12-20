import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from docx import Document
from retrieval import SearchIndex


def doc(path, text):
    d = Document()
    d.add_paragraph(text)
    d.save(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class IntegrityTests(unittest.TestCase):
    def test_manifest_and_change(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / "documents"
            folder.mkdir()
            a = folder / "A.docx"
            b = folder / "B.docx"
            doc(a, "Вместимость 12 человек.")
            doc(b, "Срок 14 дней.")
            manifest = root / "manifest.jsonl"
            rows = [{"id": "A", "sha256": digest(a)}, {"id": "B", "sha256": digest(b)},
                    {"id": "MISSING", "sha256": "0"*64}]
            manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            idx = SearchIndex.build(folder)
            self.assertEqual(idx.document_count, 2)
            self.assertTrue(any(x["file"] == "MISSING.docx" for x in idx.errors))
            idx.save(root / "index")
            self.assertEqual(SearchIndex.load(folder, root / "index").document_count, 2)
            doc(b, "Изменено 999 дней.")
            self.assertIsNone(SearchIndex.load(folder, root / "index"))
            idx2 = SearchIndex.build(folder)
            self.assertEqual(idx2.document_count, 1)
            self.assertTrue(any(x["file"] == "B.docx" and "SHA256" in x["error"] for x in idx2.errors))

    def test_without_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc(root / "TEST.docx", "Ответ в документе 12 человек.")
            idx = SearchIndex.build(root)
            self.assertEqual(idx.document_count, 1)
            self.assertFalse(idx.errors)
            self.assertEqual(idx.chunks[0].doc_id, "TEST")

    def test_duplicate_manifest_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc(root / "A.docx", "Документ с фактами.")
            (root / "manifest.jsonl").write_text('{"id":"A"}\n{"id":"A"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                SearchIndex.build(root)
