"""Build a minimal deployment directory. Run locally from the training environment."""
import argparse
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from train import evaluate


def prepare(out: Path):
    _, data = evaluate(pd.read_csv(ROOT / "heart.csv"))
    # Require a new directory. Do not copy the repository, notebook, CSV or checkpoint.
    out.mkdir(exist_ok=False, parents=True)
    for name in ["main.py", "requirements.txt", "index.html", "vercel.json", ".python-version"]:
        shutil.copyfile(HERE / name, out / name)
    with closing(sqlite3.connect(out / "evaluation.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE split (
                id INTEGER PRIMARY KEY CHECK(id=1),
                source INTEGER NOT NULL, train INTEGER NOT NULL, test INTEGER NOT NULL,
                CHECK(source>=train+test AND train>0 AND test>0)
            );
            CREATE TABLE results (
                percent INTEGER PRIMARY KEY CHECK(percent BETWEEN 5 AND 95 AND percent%5=0),
                tn INTEGER NOT NULL, fp INTEGER NOT NULL, fn INTEGER NOT NULL, tp INTEGER NOT NULL,
                CHECK(min(tn,fp,fn,tp)>=0)
            );
        """)
        db.execute("INSERT INTO split VALUES(1,:source,:train,:test)", data)
        db.executemany("INSERT INTO results VALUES(:percent,:tn,:fp,:fn,:tp)", data["rows"])
        valid = db.execute(
            "SELECT count(*) FROM results WHERE tn+fp+fn+tp=?", (data["test"],)
        ).fetchone()[0]
        if valid != 19 or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Aggregate validation failed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
