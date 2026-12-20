import tempfile
import unittest
from pathlib import Path
from documents import Chunk
from retrieval import SearchIndex
from release import tracked_sources
from scripts.verify_citations import verify_rows


class ReleaseTests(unittest.TestCase):
    def test_source_hash_detects_change(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "app.py"
            p.write_text("x = 1")
            before = tracked_sources(p.parent)
            p.write_text("x = 2")
            self.assertNotEqual(before, tracked_sources(p.parent))

    def test_exact_citation_validation(self):
        idx = SearchIndex(Path("."), [Chunk("C-1", "C", "п.1", "В помещении допускается 12 человек.")], [])
        row = {"id": "T", "status": "answered", "sources": [{"chunk_id": "C-1", "doc_id": "C",
               "location": "п.1", "excerpt": "12 человек", "source_type": "local"}]}
        self.assertFalse(verify_rows([row], idx)["errors"])
        row["sources"][0]["excerpt"] = "99 человек"
        self.assertEqual(verify_rows([row], idx)["local_citations_verified"], 0)
