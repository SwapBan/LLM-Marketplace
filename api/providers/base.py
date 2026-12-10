import re


class QuotaError(Exception):
    """Provider can't take the job right now (no credit/quota/capacity). Router tries the next one."""


class Provider:
    name = "base"

    def unavailable_reason(self) -> str | None:
        """Return why this provider can't be used (missing config/package), or None if ready."""
        return None

    def train(self, job_id: int, texts: list[str], hf_model: str, epochs: int, log) -> dict:
        """Run training. Return {"final_loss", "loss_curve", "adapter_tar": bytes}.

        Raise QuotaError for quota/credit/capacity problems; any other exception is a real failure.
        """
        raise NotImplementedError


_QUOTA_RE = re.compile(
    r"quota|credit|billing|insufficient|limit (reached|exceeded)|rate.?limit|"
    r"no (gpu|capacity)|out of (gpu|hours)|payment required|\b402\b|\b429\b",
    re.I,
)


def looks_like_quota_error(text: str) -> bool:
    """Heuristic: providers don't report 'out of free quota' cleanly, so match on the message."""
    return bool(_QUOTA_RE.search(text))
