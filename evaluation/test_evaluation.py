from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import main
from fastapi import HTTPException
from prepare_release import prepare


class TestRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        out = Path(temp.name) / "release"
        cls.data = prepare(out)
        cls.addClassCleanup(setattr, main, "DB", main.DB)
        main.DB = out / "evaluation.sqlite3"

    def test_all_thresholds(self):
        self.assertEqual(main.health()["thresholds"], 19)
        for expected in self.data["rows"]:
            row = main.evaluation(expected["percent"])
            self.assertEqual({k: row[k] for k in expected}, expected)
            self.assertAlmostEqual(row["accuracy"], (row["tp"] + row["tn"]) / row["test"])

    def test_invalid_threshold(self):
        for value in (0, 9, 100):
            with self.assertRaises(HTTPException) as rejected:
                main.evaluation(value)
            self.assertEqual(rejected.exception.status_code, 422)

    def test_write_rejected(self):
        with self.assertRaises(HTTPException):
            main.query("DELETE FROM results RETURNING percent")
        self.assertEqual(main.health()["thresholds"], 19)

    def test_minimal_release(self):
        self.assertEqual({item.name for item in main.DB.parent.iterdir()}, {
            "evaluation.sqlite3", "main.py", "index.html", "requirements.txt",
            "vercel.json", ".python-version",
        })
        self.assertEqual(main.query("SELECT count(*) AS n FROM sqlite_master WHERE type='table'")["n"], 2)
