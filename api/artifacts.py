"""Common artifact store: every provider's adapter ends up here, so the rest of
the app never depends on where training ran.

Local directory for now (api/artifacts/). Swap save() for S3/R2 later without
touching the providers.
"""
from pathlib import Path

ROOT = Path(__file__).parent / "artifacts"


def save_adapter(job_id: int, tar_bytes: bytes) -> str:
    ROOT.mkdir(exist_ok=True)
    path = ROOT / f"job-{job_id}.tar.gz"
    path.write_bytes(tar_bytes)
    return f"file://{path}"
