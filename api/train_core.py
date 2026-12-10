"""Provider-independent LoRA training code.

Every provider (Modal, Lightning, Kaggle) runs exactly this module, so results
look the same everywhere. Heavy imports are inside functions so the API server
can import this file without torch installed.
"""
import io
import tarfile


def train(texts, hf_model, out_dir, epochs=1, lr=2e-4, rank=8):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              DataCollatorForLanguageModeling, Trainer, TrainingArguments)

    # T4 GPUs (Colab/Kaggle/Lightning free tiers) have no bf16: use fp32 weights + fp16 autocast.
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(hf_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_model, torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    model = get_peft_model(
        model,
        LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.05,
                   task_type="CAUSAL_LM", target_modules="all-linear"),
    )

    ds = Dataset.from_dict({"text": texts}).map(
        lambda b: tok(b["text"], truncation=True, max_length=512),
        batched=True, remove_columns=["text"],
    )
    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=4, logging_steps=5, save_strategy="no",
        bf16=bf16, fp16=torch.cuda.is_available() and not bf16, report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    result = trainer.train()

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {"final_loss": result.training_loss, "loss_curve": losses}


def pack_dir(path: str) -> bytes:
    """tar.gz a directory into bytes (LoRA adapters are small enough to return directly)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(path, arcname="adapter")
    return buf.getvalue()
