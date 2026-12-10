"""Runs training jobs in a background thread and records progress in the DB.

The actual training is delegated to the provider router (see providers/__init__.py).
"""
import json
import time
import traceback
from contextlib import closing

import artifacts
import providers

# Ollama-style name -> Hugging Face id. Permissive (Apache 2.0) bases only.
ALLOWED_BASES = {
    "qwen2.5:0.5b": "Qwen/Qwen2.5-0.5B",
    "qwen2.5:1.5b": "Qwen/Qwen2.5-1.5B",
}
MAX_CHUNKS = 200


def run_job(job_id: int, db) -> None:
    def update(**fields):
        cols = ", ".join(f"{k}=?" for k in fields)
        with closing(db()) as c:
            c.execute(f"UPDATE training_jobs SET {cols} WHERE id=?", (*fields.values(), job_id))
            c.commit()

    def log(msg: str):
        with closing(db()) as c:
            c.execute(
                "UPDATE training_jobs SET logs = logs || ? WHERE id=?",
                (f"[{time.strftime('%H:%M:%S')}] {msg}\n", job_id),
            )
            c.commit()

    with closing(db()) as c:
        job = dict(c.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone())
        texts = [r["text"] for r in c.execute(
            "SELECT text FROM chunks WHERE bank_id=? LIMIT ?", (job["bank_id"], MAX_CHUNKS))]

    try:
        update(status="running")
        log(f"{len(texts)} chunks; base {job['base_model']}; "
            f"provider order: {', '.join(providers.configured_order())}")
        hf_model = ALLOWED_BASES[job["base_model"]]

        provider, result = providers.run(job_id, texts, hf_model, job["epochs"], log)

        adapter_uri = artifacts.save_adapter(job_id, result.pop("adapter_tar"))
        update(status="succeeded", provider=provider, adapter_uri=adapter_uri,
               metrics=json.dumps(result))
        with closing(db()) as c:
            c.execute("UPDATE models SET status='ready' WHERE id=?", (job["model_id"],))
            c.commit()
        log(f"Training finished on {provider}.")
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        update(status="failed")
        with closing(db()) as c:
            c.execute("UPDATE models SET status='failed' WHERE id=?", (job["model_id"],))
            c.commit()
