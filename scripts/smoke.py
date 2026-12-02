"""Smoke checks run by smoke.sh (GPU). Each check prints one PASS/FAIL line."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
PY = sys.executable
RUN = f"smoke_{socket.gethostname()}"
TINY = ["mazes_per_step=4", "group_size=4", "eval_every=2", "ckpt_every=2", "eval_per_band=2", "eval_samples=2",
        "showcase_per_band=1", "showcase_samples=1", "deadline=null"]
failures = []


def check(name, ok, detail=""):
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'} {detail}".rstrip(), flush=True)
    if not ok:
        failures.append(name)
    return ok


def sh(args, log):
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT)
    return rc, time.time() - t0, Path(log).read_text()


rc, _, out = sh([PY, "-c", "import torch,vllm;print(torch.__version__,vllm.__version__,torch.cuda.is_available(),"
                 "torch.cuda.get_device_name(0))"], "smoke_import.log")
check("cuda+vllm import", rc == 0 and "True" in out, out.strip().splitlines()[-1] if out.strip() else "")
check("hf token", bool(os.environ.get("HF_TOKEN")), "(HF_TOKEN env var)")

rc, _, out = sh([PY, "-m", "pytest", "-q", "tests/test_maze.py"], "smoke_pytest.log")
check("maze unit tests", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")

for d in (f"runs/{RUN}", f"checkpoints/{RUN}"):
    shutil.rmtree(d, ignore_errors=True)
train = [PY, "-m", "rerosion.train", "--arm", "B", "--seed", "0", "--run-id", RUN,
         "--bands", "config/bands_default.json", "--set", *TINY]
rc, secs, out = sh(train + ["max_steps=2"], "smoke_train1.log")
backend = next((l.split("backend=")[1].split()[0] for l in out.splitlines() if "backend=" in l), "?")
check("train 2 steps (arm B)", rc == 0 and "STOPPED" in out, f"{secs:.0f}s backend={backend}")
if rc != 0:
    print("\n".join(out.splitlines()[-25:]))
check("vllm backend", backend == "vllm", "(HF generate fallback is slower but works)" if backend == "hf" else "")
run_dir = Path("runs") / RUN
steps = [json.loads(l) for l in (run_dir / "train_steps.jsonl").read_text().splitlines()] if (run_dir / "train_steps.jsonl").exists() else []
if steps:
    print(f"INFO step_time_s={[round(s['step_time_s'], 1) for s in steps]} buffer={steps[-1]['buffer_size']} "
          f"n_replayed={[s['n_replayed'] for s in steps]} reward={[s['mean_reward'] for s in steps]}")
evals = (run_dir / "eval.jsonl").read_text().splitlines() if (run_dir / "eval.jsonl").exists() else []
check("logs written", len(steps) == 2 and len(evals) > 0 and (run_dir / "showcase.jsonl").exists(),
      f"steps={len(steps)} eval_lines={len(evals)}")
check("checkpoint saved", (Path("checkpoints") / RUN / "state.pt").exists())

rc, secs, out = sh(train + ["max_steps=3"], "smoke_train2.log")
check("resume from checkpoint", rc == 0 and "resumed" in out and "step=3" in out, f"{secs:.0f}s")
if rc != 0:
    print("\n".join(out.splitlines()[-25:]))
check("hf push", "[hf]" not in out and bool(os.environ.get("HF_TOKEN")),
      next((l for l in out.splitlines() if "[hf]" in l), ""))

rc, _, out = sh([PY, "-c", "import torch;print(torch.cuda.mem_get_info())"], "smoke_mem.log")
print("INFO full output logs: smoke_*.log; GPU memory is reported per-process in smoke_train*.log", flush=True)
print("SMOKE: PASS" if not failures else f"SMOKE: FAIL {','.join(failures)}", flush=True)
