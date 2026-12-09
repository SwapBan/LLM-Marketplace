# LLM Marketplace (basic MVP)

Build a knowledge bank, "train" a RAG model on it, list it, and let others buy and query it.

## Run

```sh
cd api
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000. Optional: run [Ollama](https://ollama.com) with `ollama pull qwen2.5:0.5b` for real answers. Without it, only the retrieved context is returned.

## Current limitations
- Auth is a placeholder (`X-User` header).
- Purchases are mocked and no payment is taken.
- "Training" is keyword-based RAG, not embeddings or fine-tuning.
- Models are queried through the server and cannot be downloaded.

## Next steps
Real auth, Stripe, embeddings (pgvector), file uploads, LoRA fine-tuning jobs, downloadable packages and licensing.
