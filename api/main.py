"""Basic LLM Marketplace MVP.

Flow: knowledge bank -> "train" (RAG index) -> publish listing -> buy (mock) -> query.
Auth is a placeholder: the client sends an `X-User` header with a username.
"""
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import httpx

import trainer
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

DB_PATH = Path(__file__).parent / "market.db"
STATIC = Path(__file__).parent / "static"
OLLAMA_URL = "http://localhost:11434/api/generate"

app = FastAPI(title="LLM Marketplace")


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(db()) as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS banks(
                id INTEGER PRIMARY KEY, owner TEXT, name TEXT);
            CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY, bank_id INTEGER, text TEXT);
            CREATE TABLE IF NOT EXISTS models(
                id INTEGER PRIMARY KEY, owner TEXT, bank_id INTEGER,
                name TEXT, base_model TEXT, system_prompt TEXT,
                status TEXT DEFAULT 'ready');
            CREATE TABLE IF NOT EXISTS listings(
                id INTEGER PRIMARY KEY, model_id INTEGER UNIQUE,
                title TEXT, description TEXT, price_cents INTEGER);
            CREATE TABLE IF NOT EXISTS purchases(
                id INTEGER PRIMARY KEY, buyer TEXT, listing_id INTEGER,
                UNIQUE(buyer, listing_id));
            CREATE TABLE IF NOT EXISTS training_jobs(
                id INTEGER PRIMARY KEY, owner TEXT, model_id INTEGER, bank_id INTEGER,
                base_model TEXT, epochs INTEGER, status TEXT DEFAULT 'queued',
                logs TEXT DEFAULT '', metrics TEXT, adapter_uri TEXT, provider TEXT);
            """
        )
        try:  # migrate databases created before the provider column existed
            c.execute("ALTER TABLE training_jobs ADD COLUMN provider TEXT")
        except sqlite3.OperationalError:
            pass


init_db()


def user(x_user: str = Header(default="")) -> str:
    if not x_user.strip():
        raise HTTPException(401, "Set X-User header")
    return x_user.strip()


# ---------- helpers ----------
def tokenize(s: str):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def chunk_text(text: str, size: int = 500):
    words, out = text.split(), []
    for i in range(0, len(words), size):
        out.append(" ".join(words[i : i + size]))
    return out


def retrieve(model_id: int, question: str, k: int = 3):
    with closing(db()) as c:
        m = c.execute("SELECT bank_id FROM models WHERE id=?", (model_id,)).fetchone()
        rows = c.execute("SELECT text FROM chunks WHERE bank_id=?", (m["bank_id"],)).fetchall()
    q = tokenize(question)
    scored = sorted(rows, key=lambda r: len(q & tokenize(r["text"])), reverse=True)
    return [r["text"] for r in scored[:k]]


# ---------- schemas ----------
class BankIn(BaseModel):
    name: str


class DocIn(BaseModel):
    text: str


class ModelIn(BaseModel):
    name: str
    bank_id: int
    base_model: str = "qwen2.5:0.5b"
    system_prompt: str = "Answer using only the provided context."


class ListingIn(BaseModel):
    model_id: int
    title: str
    description: str = ""
    price_cents: int = 0


class QueryIn(BaseModel):
    question: str


class TrainIn(BaseModel):
    name: str
    bank_id: int
    base_model: str = "qwen2.5:0.5b"
    epochs: int = 1


# ---------- training jobs ----------
@app.get("/train/bases")
def train_bases():
    return list(trainer.ALLOWED_BASES)


@app.post("/train")
def start_training(t: TrainIn, u: str = Depends(user)):
    if t.base_model not in trainer.ALLOWED_BASES:
        raise HTTPException(400, f"Base model must be one of {list(trainer.ALLOWED_BASES)}")
    if not 1 <= t.epochs <= 5:
        raise HTTPException(400, "epochs must be 1-5")
    with closing(db()) as c:
        if not c.execute("SELECT 1 FROM banks WHERE id=? AND owner=?", (t.bank_id, u)).fetchone():
            raise HTTPException(404, "Bank not found")
        if not c.execute("SELECT 1 FROM chunks WHERE bank_id=?", (t.bank_id,)).fetchone():
            raise HTTPException(400, "Bank has no documents")
        cur = c.execute(
            "INSERT INTO models(owner,bank_id,name,base_model,system_prompt,status) "
            "VALUES(?,?,?,?,?,'training')",
            (u, t.bank_id, t.name, t.base_model, "Answer using only the provided context."),
        )
        model_id = cur.lastrowid
        cur = c.execute(
            "INSERT INTO training_jobs(owner,model_id,bank_id,base_model,epochs) VALUES(?,?,?,?,?)",
            (u, model_id, t.bank_id, t.base_model, t.epochs),
        )
        job_id = cur.lastrowid
        c.commit()
    threading.Thread(target=trainer.run_job, args=(job_id, db), daemon=True).start()
    return {"job_id": job_id, "model_id": model_id}


@app.get("/train/{job_id}")
def job_status(job_id: int, u: str = Depends(user)):
    with closing(db()) as c:
        row = c.execute("SELECT * FROM training_jobs WHERE id=? AND owner=?", (job_id, u)).fetchone()
    if not row:
        raise HTTPException(404, "Job not found")
    return dict(row)


# ---------- knowledge banks ----------
@app.post("/banks")
def create_bank(b: BankIn, u: str = Depends(user)):
    with closing(db()) as c:
        cur = c.execute("INSERT INTO banks(owner,name) VALUES(?,?)", (u, b.name))
        c.commit()
        return {"id": cur.lastrowid, "name": b.name}


@app.get("/banks")
def my_banks(u: str = Depends(user)):
    with closing(db()) as c:
        return [dict(r) for r in c.execute("SELECT * FROM banks WHERE owner=?", (u,))]


@app.post("/banks/{bank_id}/documents")
def add_document(bank_id: int, d: DocIn, u: str = Depends(user)):
    with closing(db()) as c:
        bank = c.execute("SELECT * FROM banks WHERE id=? AND owner=?", (bank_id, u)).fetchone()
        if not bank:
            raise HTTPException(404, "Bank not found")
        parts = chunk_text(d.text)
        c.executemany("INSERT INTO chunks(bank_id,text) VALUES(?,?)", [(bank_id, p) for p in parts])
        c.commit()
    return {"chunks_added": len(parts)}


# ---------- models ("training" = RAG index over the bank) ----------
@app.post("/models")
def create_model(m: ModelIn, u: str = Depends(user)):
    with closing(db()) as c:
        bank = c.execute("SELECT * FROM banks WHERE id=? AND owner=?", (m.bank_id, u)).fetchone()
        if not bank:
            raise HTTPException(404, "Bank not found")
        cur = c.execute(
            "INSERT INTO models(owner,bank_id,name,base_model,system_prompt) VALUES(?,?,?,?,?)",
            (u, m.bank_id, m.name, m.base_model, m.system_prompt),
        )
        c.commit()
        return {"id": cur.lastrowid, "status": "ready"}


@app.get("/models")
def my_models(u: str = Depends(user)):
    with closing(db()) as c:
        return [dict(r) for r in c.execute("SELECT * FROM models WHERE owner=?", (u,))]


# ---------- marketplace ----------
@app.post("/listings")
def publish(l: ListingIn, u: str = Depends(user)):
    with closing(db()) as c:
        m = c.execute("SELECT * FROM models WHERE id=? AND owner=?", (l.model_id, u)).fetchone()
        if not m:
            raise HTTPException(404, "Model not found")
        if m["status"] != "ready":
            raise HTTPException(409, f"Model is {m['status']}, not ready")
        try:
            cur = c.execute(
                "INSERT INTO listings(model_id,title,description,price_cents) VALUES(?,?,?,?)",
                (l.model_id, l.title, l.description, l.price_cents),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Already listed")
        c.commit()
        return {"id": cur.lastrowid}


@app.get("/listings")
def browse(q: str = ""):
    with closing(db()) as c:
        rows = c.execute(
            """SELECT l.*, m.owner, m.base_model FROM listings l
               JOIN models m ON m.id=l.model_id
               WHERE l.title LIKE ? OR l.description LIKE ?""",
            (f"%{q}%", f"%{q}%"),
        ).fetchall()
        return [dict(r) for r in rows]


@app.post("/listings/{listing_id}/buy")
def buy(listing_id: int, u: str = Depends(user)):
    """Mock purchase: no payment is taken."""
    with closing(db()) as c:
        if not c.execute("SELECT 1 FROM listings WHERE id=?", (listing_id,)).fetchone():
            raise HTTPException(404, "Listing not found")
        c.execute("INSERT OR IGNORE INTO purchases(buyer,listing_id) VALUES(?,?)", (u, listing_id))
        c.commit()
    return {"purchased": True}


@app.post("/listings/{listing_id}/query")
async def query(listing_id: int, body: QueryIn, u: str = Depends(user)):
    with closing(db()) as c:
        row = c.execute(
            """SELECT m.* FROM listings l JOIN models m ON m.id=l.model_id
               WHERE l.id=?""",
            (listing_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Listing not found")
        owned = row["owner"] == u or c.execute(
            "SELECT 1 FROM purchases WHERE buyer=? AND listing_id=?", (u, listing_id)
        ).fetchone()
    if not owned:
        raise HTTPException(403, "Purchase required")

    context = retrieve(row["id"], body.question)
    prompt = (
        f"{row['system_prompt']}\n\nContext:\n" + "\n---\n".join(context)
        + f"\n\nQuestion: {body.question}\nAnswer:"
    )
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                OLLAMA_URL, json={"model": row["base_model"], "prompt": prompt, "stream": False}
            )
            r.raise_for_status()
            answer = r.json()["response"]
    except Exception:
        answer = "(Ollama not reachable; showing retrieved context only)"
    return {"answer": answer, "context": context}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
