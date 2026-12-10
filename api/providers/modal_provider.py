from .base import Provider, QuotaError, looks_like_quota_error


class ModalProvider(Provider):
    name = "modal"

    def unavailable_reason(self):
        try:
            import modal  # noqa: F401
        except ImportError:
            return "modal package not installed"
        return None

    def train(self, job_id, texts, hf_model, epochs, log):
        import modal

        log("Submitting to Modal (first run may take minutes to build the image)...")
        try:
            fn = modal.Function.from_name("llm-marketplace-train", "train_lora")
            return fn.remote(job_id, texts, hf_model, epochs)
        except Exception as e:
            if looks_like_quota_error(str(e)):
                raise QuotaError(str(e)) from e
            raise
