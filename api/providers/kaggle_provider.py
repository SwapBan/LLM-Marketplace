"""Kaggle provider (UNTESTED). Slowest option, meant as a last resort.

Kaggle has no "run job" API, so we push a one-off notebook (script kernel) with the
data embedded in it, poll its status, and download its output. Needs the `kaggle`
CLI and credentials (KAGGLE_USERNAME + KAGGLE_KEY, or ~/.kaggle/kaggle.json).
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .base import Provider, QuotaError, looks_like_quota_error

_HERE = Path(__file__).resolve().parent.parent
POLL_SECONDS = 20
TIMEOUT_SECONDS = 60 * 60


def _sh(args, cwd=None):
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        if looks_like_quota_error(out):
            raise QuotaError(out.strip())
        raise RuntimeError(f"{' '.join(args)} failed:\n{out.strip()}")
    return out


class KaggleProvider(Provider):
    name = "kaggle"

    def unavailable_reason(self):
        if not shutil.which("kaggle"):
            return "kaggle CLI not installed (pip install kaggle)"
        if not os.getenv("KAGGLE_USERNAME"):
            return "KAGGLE_USERNAME not set"
        return None

    def train(self, job_id, texts, hf_model, epochs, log):
        user = os.environ["KAGGLE_USERNAME"]
        slug = f"llm-market-job-{job_id}"
        ref = f"{user}/{slug}"

        script = (
            "import subprocess, sys, json\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft', 'datasets', 'accelerate'], check=True)\n"
            + (_HERE / "train_core.py").read_text()
            + "\n\nTEXTS = json.loads(" + repr(json.dumps(texts)) + ")\n"
            + f"res = train(TEXTS, {hf_model!r}, '/kaggle/working/adapter_out', epochs={epochs})\n"
            + "open('/kaggle/working/adapter.tar.gz', 'wb').write(pack_dir('/kaggle/working/adapter_out'))\n"
            + "json.dump(res, open('/kaggle/working/result.json', 'w'))\n"
        )
        meta = {
            "id": ref, "title": slug, "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "script.py").write_text(script)
            (d / "kernel-metadata.json").write_text(json.dumps(meta))

            log("Pushing Kaggle kernel (queue times can be long)...")
            _sh(["kaggle", "kernels", "push", "-p", str(d)])

            deadline = time.time() + TIMEOUT_SECONDS
            while True:
                status = _sh(["kaggle", "kernels", "status", ref]).upper()
                if "COMPLETE" in status:
                    break
                if "ERROR" in status or "CANCEL" in status:
                    raise RuntimeError(f"Kaggle kernel ended badly: {status.strip()}")
                if time.time() > deadline:
                    raise QuotaError("Kaggle kernel timed out waiting to finish")
                log("Kaggle: still running/queued...")
                time.sleep(POLL_SECONDS)

            out_dir = d / "out"
            _sh(["kaggle", "kernels", "output", ref, "-p", str(out_dir)])
            result = json.loads((out_dir / "result.json").read_text())
            result["adapter_tar"] = (out_dir / "adapter.tar.gz").read_bytes()
            return result
