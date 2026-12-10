"""Lightning AI provider (UNVERIFIED).

Written from memory of the `lightning_sdk` API (Studio, Machine). Method names and
free-tier support for API-launched machines need checking against Lightning's docs
before relying on this.

Env: LIGHTNING_USER_ID, LIGHTNING_API_KEY (read by the SDK), LIGHTNING_TEAMSPACE,
     LIGHTNING_USERNAME.
"""
import json
import os
import tempfile
from pathlib import Path

from .base import Provider, QuotaError, looks_like_quota_error

_HERE = Path(__file__).resolve().parent.parent

_RUNNER = """
import json, train_core
texts = json.load(open("texts.json"))
res = train_core.train(texts, {hf_model!r}, "adapter_out", epochs={epochs})
open("adapter.tar.gz", "wb").write(train_core.pack_dir("adapter_out"))
json.dump(res, open("result.json", "w"))
"""


class LightningProvider(Provider):
    name = "lightning"

    def unavailable_reason(self):
        try:
            import lightning_sdk  # noqa: F401
        except ImportError:
            return "lightning-sdk not installed"
        for var in ("LIGHTNING_USER_ID", "LIGHTNING_API_KEY", "LIGHTNING_TEAMSPACE", "LIGHTNING_USERNAME"):
            if not os.getenv(var):
                return f"{var} not set"
        return None

    def train(self, job_id, texts, hf_model, epochs, log):
        from lightning_sdk import Machine, Studio

        studio = None
        try:
            studio = Studio(name="llm-market-trainer", teamspace=os.environ["LIGHTNING_TEAMSPACE"],
                            user=os.environ["LIGHTNING_USERNAME"], create_ok=True)
            log("Starting Lightning studio on a T4 (UNVERIFIED integration)...")
            studio.start(Machine.T4)

            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                (d / "texts.json").write_text(json.dumps(texts))
                (d / "run_job.py").write_text(_RUNNER.format(hf_model=hf_model, epochs=epochs))
                for local in (d / "texts.json", d / "run_job.py", _HERE / "train_core.py"):
                    studio.upload_file(str(local), local.name)

                log("Installing dependencies and training...")
                out = studio.run("pip install -q peft datasets accelerate transformers && python run_job.py")
                log(str(out)[-500:])

                studio.download_file("adapter.tar.gz", str(d / "adapter.tar.gz"))
                studio.download_file("result.json", str(d / "result.json"))
                result = json.loads((d / "result.json").read_text())
                result["adapter_tar"] = (d / "adapter.tar.gz").read_bytes()
                return result
        except Exception as e:
            if looks_like_quota_error(str(e)):
                raise QuotaError(str(e)) from e
            raise
        finally:
            if studio is not None:
                try:
                    studio.stop()
                except Exception:
                    pass
