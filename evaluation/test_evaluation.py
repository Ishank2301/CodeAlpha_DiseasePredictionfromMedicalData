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

    def test_damaged_aggregates(self):
        from copy import deepcopy
        from prepare_release import validate
        for key, value in (("train",0), ("source",1), ("test",7)):
            with self.assertRaises(ValueError):
                validate({**self.data, key:value})
        for change in ({"percent":4}, {"tn":-1}, {"tp":999}):
            data=deepcopy(self.data)
            data["rows"][0].update(change)
            with self.assertRaises(ValueError):
                validate(data)
        for cross_class in (True,False):
            data=deepcopy(self.data)
            data["rows"][0].update(tn=30, fp=0, fn=31, tp=0)
            data["rows"][1].update(tn=29, fp=int(not cross_class), fn=31+int(cross_class), tp=0)
            with self.assertRaisesRegex(ValueError,"Class totals|Predicted positives"):
                validate(data)

    def test_null_precision_and_bad_split(self):
        import sqlite3
        import shutil
        from unittest.mock import patch
        from contextlib import closing
        with TemporaryDirectory() as temp:
            clone=Path(temp)/"copy.db"
            shutil.copyfile(main.DB,clone)
            with patch.object(main,"DB",clone):
                with closing(sqlite3.connect(clone)) as db, db:
                    db.execute("UPDATE results SET tn=tn+fp,fn=fn+tp,fp=0,tp=0 WHERE percent=95")
                self.assertIsNone(main.evaluation(95)["precision"])
                with closing(sqlite3.connect(clone)) as db, db:
                    db.execute("PRAGMA ignore_check_constraints=ON")
                    db.execute("UPDATE split SET train=0")
                for getter in (main.health,main.evaluation):
                    with self.assertRaises(HTTPException) as exc:
                        getter()
                    self.assertEqual(exc.exception.status_code,503)

    def test_reordered_responses(self):
        import subprocess
        subprocess.run(["node",str(Path(__file__).with_name("test_slider.mjs"))],check=True)
