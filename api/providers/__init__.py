"""Provider router: try providers in order; move on only for quota/capacity problems.

Order comes from the PROVIDERS env var (default: modal,lightning,kaggle).
A real training error (bug, bad data) fails the job instead of bouncing between providers.
"""
import os

from .base import Provider, QuotaError
from .kaggle_provider import KaggleProvider
from .lightning_provider import LightningProvider
from .modal_provider import ModalProvider

REGISTRY: dict[str, type[Provider]] = {
    "modal": ModalProvider,
    "lightning": LightningProvider,
    "kaggle": KaggleProvider,
}


def configured_order() -> list[str]:
    names = [n.strip() for n in os.getenv("PROVIDERS", "modal,lightning,kaggle").split(",")]
    return [n for n in names if n in REGISTRY]


def run(job_id, texts, hf_model, epochs, log) -> tuple[str, dict]:
    """Returns (provider_name, result). Raises RuntimeError if every provider is unavailable."""
    skipped = []
    for name in configured_order():
        provider = REGISTRY[name]()
        reason = provider.unavailable_reason()
        if reason:
            log(f"Skipping {name}: {reason}")
            skipped.append(f"{name} ({reason})")
            continue
        log(f"Trying provider: {name}")
        try:
            return name, provider.train(job_id, texts, hf_model, epochs, log)
        except QuotaError as e:
            log(f"{name} out of quota/capacity, falling back: {str(e)[:300]}")
            skipped.append(f"{name} (quota)")
    raise RuntimeError("No provider could run the job: " + ", ".join(skipped or ["none configured"]))
