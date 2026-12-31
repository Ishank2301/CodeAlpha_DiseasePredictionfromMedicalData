"""Read-only evaluation service. No individual records or model inference."""
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


ROOT = Path(__file__).resolve().parent
DB = ROOT / "evaluation.sqlite3"
app = FastAPI(title="Heart dataset evaluation", docs_url=None, redoc_url=None, openapi_url=None)


def query(statement, params=()):
    try:
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            row = db.execute(statement, params).fetchone()
            if row is None:
                raise HTTPException(503, "Evaluation unavailable")
            return dict(row)
    except sqlite3.Error as exc:
        raise HTTPException(503, "Evaluation unavailable") from exc


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    row = query("""
        SELECT COUNT(*) AS thresholds
        FROM results JOIN split ON split.id=1
        WHERE tn+fp+fn+tp=test AND train>0 AND test>0 AND source>=train+test
    """)
    if row["thresholds"] != 19:
        raise HTTPException(503, "Evaluation incomplete")
    return {"status": "ok", "database": "connected", **row}


@app.get("/api/evaluation")
def evaluation(percent: int = 50):
    if percent < 5 or percent > 95 or percent % 5:
        raise HTTPException(422, "Use a multiple of 5 between 5 and 95.")
    return query("""
        SELECT percent, tn, fp, fn, tp, source, train, test,
               (tp+tn)*1.0/test AS accuracy,
               tp*1.0/NULLIF(tp+fp,0) AS precision,
               tp*1.0/NULLIF(tp+fn,0) AS recall
        FROM results JOIN split ON split.id=1
        WHERE percent=? AND tn+fp+fn+tp=test AND train>0 AND test>0 AND source>=train+test
    """, (percent,))
