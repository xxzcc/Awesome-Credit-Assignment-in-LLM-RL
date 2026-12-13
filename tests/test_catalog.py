import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_catalog import load_catalog, validate_catalog


class CatalogTests(unittest.TestCase):
    def test_editorial_drift(self):
        doc, papers = load_catalog()
        validate_catalog(doc, papers)
        for paper_id, field, value in [
            ("2511.13288", "category", "Infrastructure & Practical Methods"),
            ("2603.06859", "granularity", "Turn"),
            ("2603.21563", "title", "Stale title"),
            ("2605.21768", "scope", "Adjacent"),
            ("2605.05724", "year", 2025),
            ("2603.21563", "code_url", ""),
            ("2603.06859", "id", "2603.00000"),
            ("2603.06859", "title", None),
        ]:
            trial = deepcopy(papers)
            next(row for row in trial if row["id"] == paper_id)[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_catalog(doc, trial)
