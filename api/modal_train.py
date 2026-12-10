"""Modal GPU function. Deploy once with:  modal deploy modal_train.py

It runs the shared code in train_core.py and returns the adapter as tar.gz bytes,
so the API stores it in the common artifact store (same as the other providers).
"""
import modal

app = modal.App("llm-marketplace-train")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "peft", "datasets", "accelerate")
    .add_local_python_source("train_core")
)


@app.function(image=image, gpu="A10G", timeout=60 * 60)
def train_lora(job_id: int, texts: list[str], hf_model: str, epochs: int = 1) -> dict:
    import train_core

    out = f"/tmp/job-{job_id}"
    result = train_core.train(texts, hf_model, out, epochs=epochs)
    result["adapter_tar"] = train_core.pack_dir(out)
    return result
