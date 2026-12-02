"""Local JSONL logs per run plus best-effort pushes to the private HF dataset repo."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

HF_REPO = os.environ.get("RE_HF_REPO", "gabrielgramicelli/recovery-erosion-logs")


class RunLogger:
    def __init__(self, root: str | Path, run_id: str):
        self.run_id = run_id
        self.dir = Path(root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, records: dict | list[dict]) -> None:
        records = [records] if isinstance(records, dict) else records
        with open(self.dir / f"{name}.jsonl", "a") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def push(self) -> bool:
        return push_folder(self.dir, f"runs/{self.run_id}", f"{self.run_id}: sync")


def _api():
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    api = HfApi(token=token)
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    return api


def push_folder(local: str | Path, path_in_repo: str, message: str, retries: int = 3) -> bool:
    """Upload a folder; never raises (a failed push must not kill a training run)."""
    for attempt in range(retries):
        try:
            api = _api()
            if api is None:
                print("[hf] HF_TOKEN not set; skipping push", flush=True)
                return False
            api.upload_folder(folder_path=str(local), path_in_repo=path_in_repo, repo_id=HF_REPO,
                              repo_type="dataset", commit_message=message)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[hf] push failed ({attempt + 1}/{retries}): {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return False


def push_file(local: str | Path, path_in_repo: str, message: str) -> bool:
    try:
        api = _api()
        if api is None:
            print("[hf] HF_TOKEN not set; skipping push", flush=True)
            return False
        api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=HF_REPO,
                        repo_type="dataset", commit_message=message)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[hf] push failed: {e}", flush=True)
        return False


def download_file(path_in_repo: str, dest: str | Path) -> bool:
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(HF_REPO, path_in_repo, repo_type="dataset", token=os.environ.get("HF_TOKEN"),
                            force_download=True)
        Path(dest).write_bytes(Path(p).read_bytes())
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[hf] download of {path_in_repo} failed: {e}", flush=True)
        return False
