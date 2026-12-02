"""GPU preflight: 2 tiny training steps (arm B logic, replay on) + resume. Tries vLLM, then HF generate.

Writes the working backend to logs/preflight.done. Extra config overrides via env PREFLIGHT_SET.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
TINY = ["mazes_per_step=4", "group_size=4", "eval_every=2", "ckpt_every=2", "eval_per_band=2", "eval_samples=2",
        "showcase_per_band=1", "showcase_samples=1", "deadline=null"] + os.environ.get("PREFLIGHT_SET", "").split()


def attempt(backend: str) -> bool:
    shutil.rmtree("runs/preflight", ignore_errors=True)
    shutil.rmtree("checkpoints/preflight", ignore_errors=True)
    base = [sys.executable, "-m", "rerosion.train", "--arm", "B", "--seed", "0", "--run-id", "preflight",
            "--bands", "config/bands_default.json", "--set", *TINY, f"backend={backend}"]
    for max_steps, must_resume in ((2, False), (3, True)):
        t0 = time.time()
        res = subprocess.run(base + [f"max_steps={max_steps}"], capture_output=True, text=True)
        out = res.stdout + res.stderr
        ok = res.returncode == 0 and f"step={max_steps}" in out and (not must_resume or "resumed" in out)
        used = next((l.split("backend=")[1].split()[0] for l in out.splitlines() if "backend=" in l), "?")
        ok = ok and used == backend
        print(f"CHECK {backend} train to step {max_steps}{' (resume)' if must_resume else ''}: "
              f"{'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s", flush=True)
        print("\n".join(l for l in out.splitlines() if l.startswith(("[train]", "[eval]")))[-1500:], flush=True)
        if not ok:
            print("\n".join(out.splitlines()[-30:]), flush=True)
            return False
    return True


for backend in ("vllm", "hf"):
    if attempt(backend):
        Path("logs/preflight.done").write_text(backend)
        print(f"PREFLIGHT: PASS backend={backend}", flush=True)
        sys.exit(0)
Path("logs/preflight.done").write_text("hf")
print("PREFLIGHT: FAIL (continuing with backend=hf)", flush=True)
