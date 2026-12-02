"""Offline analysis (CPU). Reads runs/<run_id>/*.jsonl (download from HF first) -> <out>/curves.png + <out>/summary.md.

python analysis/analyze.py [--runs runs] [--out runs/analysis]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RNG = np.random.default_rng(0)
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def dedup(records: list[dict], key) -> list[dict]:
    """Resumed runs re-log steps after the last checkpoint; keep the last record per key."""
    return list({key(r): r for r in records}.values())


def load(runs_dir: Path) -> dict:
    runs = {}
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith(("smoke", "cpu", "preflight", "analysis"))):
        steps = dedup(read_jsonl(d / "train_steps.jsonl"), lambda r: r["step"])
        evals = dedup(read_jsonl(d / "eval.jsonl"), lambda r: (r["step"], r["mode"], r["band"]))
        if not steps or not evals:
            continue
        runs[d.name] = {"arm": steps[0]["arm"], "seed": steps[0]["seed"], "steps": sorted(steps, key=lambda r: r["step"]),
                        "evals": evals}
    return runs


def curve(run: dict, mode: str, band: int) -> tuple[np.ndarray, np.ndarray]:
    ev = sorted((r for r in run["evals"] if r["mode"] == mode and r["band"] == band), key=lambda r: r["step"])
    return np.array([r["step"] for r in ev]), np.array([r["success_rate"] for r in ev])


def exposure(run: dict, band: int, window: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """E(t): share of successful training episodes with >=1 mistake, smoothed over `window` steps."""
    st = [(r["step"], r["frac_success_with_recovery_by_band"].get(str(band), r["frac_success_with_recovery_by_band"].get(band)))
          for r in run["steps"]]
    st = [(s, v) for s, v in st if v is not None]
    if not st:
        return np.array([]), np.array([])
    s, v = map(np.array, zip(*st))
    k = min(window, len(v))
    return s[k - 1:], np.convolve(v, np.ones(k) / k, mode="valid")


def bands_of(runs: dict) -> list[int]:
    return sorted({r["band"] for run in runs.values() for r in run["evals"]})


def plot_curves(runs: dict, out: Path) -> None:
    bands = bands_of(runs)
    arms = sorted({r["arm"] for r in runs.values()})
    fig, axes = plt.subplots(3, len(bands), figsize=(4 * len(bands), 10), squeeze=False)
    colors = dict(zip(arms, ["C0", "C1", "C2", "C3"]))
    for j, b in enumerate(bands):
        for name, run in runs.items():
            for i, (label, xy) in enumerate((("S clean", curve(run, "clean", b)), ("R injected", curve(run, "injected", b)),
                                             ("E exposure", exposure(run, b)))):
                if len(xy[0]):
                    axes[i, j].plot(*xy, color=colors[run["arm"]], alpha=0.6, label=run["arm"])
                axes[i, j].set_title(f"{label} — band {b}")
        for i in range(3):
            axes[i, j].set_xlabel("step")
    h, l = axes[0, 0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)


def per_maze_rates(record: dict, half: int | None = None) -> dict:
    """Per-maze success rate; half=0/1 uses alternating mazes for cross-fitting."""
    items = sorted(record["per_maze"].items())
    if half is not None:
        items = items[half::2]
    return {k: v[0] / v[1] for k, v in items}


def erosion_crossfit(run: dict, band: int) -> float | None:
    """max_t R(t) - R(final), argmax picked on one half of the eval mazes and evaluated on the other (2-fold)."""
    ev = sorted((r for r in run["evals"] if r["mode"] == "injected" and r["band"] == band), key=lambda r: r["step"])
    if len(ev) < 3:
        return None
    vals = []
    for pick, score in ((0, 1), (1, 0)):
        r_pick = [np.mean(list(per_maze_rates(r, pick).values())) for r in ev]
        r_score = [np.mean(list(per_maze_rates(r, score).values())) for r in ev]
        vals.append(r_score[int(np.argmax(r_pick))] - r_score[-1])
    return float(np.mean(vals))


def bootstrap_ci(x: list[float], n: int = 5000) -> tuple[float, float]:
    x = np.asarray(x)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    m = [RNG.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def erosion_test(runs: dict) -> None:
    say("## Erosion test (max_t R(t) − R(final), 2-fold cross-fitted)")
    for arm in sorted({r["arm"] for r in runs.values()}):
        say(f"\n### Arm {arm}")
        for b in bands_of(runs):
            vals = [e for run in runs.values() if run["arm"] == arm for e in [erosion_crossfit(run, b)] if e is not None]
            if vals:
                lo, hi = bootstrap_ci(vals)
                say(f"- band {b}: erosion mean={np.mean(vals):+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}] (n_runs={len(vals)}) "
                    f"[source: runs/*/eval.jsonl mode=injected]")


def ordering_test(runs: dict) -> None:
    say("\n## Ordering test (cross-correlation of ΔE and ΔR, arm A)")
    for b in bands_of(runs):
        best = []
        for run in (r for r in runs.values() if r["arm"] == "A"):
            rs, rv = curve(run, "injected", b)
            es, ev = exposure(run, b)
            if len(rs) < 4 or len(es) < 4:
                continue
            e_at = np.interp(rs, es, ev)
            de, dr = np.diff(e_at), np.diff(rv)
            if de.std() == 0 or dr.std() == 0:
                continue
            lags = range(-2, 3)
            cc = {lag: np.corrcoef(de[max(0, -lag):len(de) - max(0, lag)], dr[max(0, lag):len(dr) - max(0, -lag)])[0, 1]
                  for lag in lags if len(de) - abs(lag) >= 3}
            if cc:
                best.append(max(cc, key=lambda k: cc[k]))
        if best:
            say(f"- band {b}: lag (eval intervals) maximizing corr(ΔE_t, ΔR_t+lag) per run: {best}; "
                f"positive = E leads R [source: train_steps.jsonl + eval.jsonl]")


def dose_response(runs: dict) -> None:
    say("\n## Dose-response (arm A): first step S>=0.8 vs step of R peak")
    for b in bands_of(runs):
        pairs = []
        for run in (r for r in runs.values() if r["arm"] == "A"):
            ss, sv = curve(run, "clean", b)
            rs, rv = curve(run, "injected", b)
            mastered = ss[sv >= 0.8]
            pairs.append((int(mastered[0]) if len(mastered) else None, int(rs[np.argmax(rv)]) if len(rv) else None))
        say(f"- band {b}: (mastery step, R-peak step) per run = {pairs}")


def causal_test(runs: dict) -> None:
    say("\n## Causal test: R at matched S (interpolated), arms A vs B vs C")
    for b in bands_of(runs):
        s_targets = []
        for run in runs.values():
            _, sv = curve(run, "clean", b)
            s_targets.append(sv.max())
        s_match = min(s_targets)  # highest S that every run reaches
        row = {}
        for arm in sorted({r["arm"] for r in runs.values()}):
            vals = []
            for run in (r for r in runs.values() if r["arm"] == arm):
                ss, sv = curve(run, "clean", b)
                rs, rv = curve(run, "injected", b)
                hit = np.nonzero(sv >= s_match)[0]
                if len(hit):
                    t = ss[hit[-1]]
                    vals.append(float(np.interp(t, rs, rv)))
            row[arm] = vals
        say(f"- band {b} (S={s_match:.2f}): " + "; ".join(f"{a}: R={np.mean(v):.3f}±{np.std(v):.3f} (n={len(v)})"
                                                          for a, v in row.items() if v))
    say("\n### Paired per-maze test, final eval, injected (B−A, C−A, B−C), mean diff and sign-flip p-value")
    for b in bands_of(runs):
        finals = defaultdict(dict)
        for run in runs.values():
            ev = [r for r in run["evals"] if r["mode"] == "injected" and r["band"] == b]
            if ev:
                last = max(ev, key=lambda r: r["step"])
                for k, v in per_maze_rates(last).items():
                    finals[run["arm"]].setdefault(k, []).append(v)
        for x, y in (("B", "A"), ("C", "A"), ("B", "C")):
            if x in finals and y in finals:
                common = sorted(set(finals[x]) & set(finals[y]))
                d = np.array([np.mean(finals[x][k]) - np.mean(finals[y][k]) for k in common])
                if len(d):
                    flips = RNG.choice([-1, 1], (5000, len(d))) * d
                    p = float((np.abs(flips.mean(1)) >= abs(d.mean())).mean())
                    say(f"- band {b} {x}−{y}: {d.mean():+.3f} (n_mazes={len(d)}, p={p:.3f})")


def null_report(runs: dict) -> None:
    say("\n## Null check (arm A): does R simply track S?")
    for b in bands_of(runs):
        cors = []
        for run in (r for r in runs.values() if r["arm"] == "A"):
            _, sv = curve(run, "clean", b)
            _, rv = curve(run, "injected", b)
            if len(sv) >= 3 and sv.std() > 0 and rv.std() > 0:
                cors.append(np.corrcoef(sv, rv)[0, 1])
        if cors:
            say(f"- band {b}: corr(S, R) across evals = {np.mean(cors):+.2f} (per-run {np.round(cors, 2).tolist()})"
                + ("  -> R tracks S; no erosion signal in this band." if np.mean(cors) > 0.8 else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--download", action="store_true", help="snapshot_download the HF logs repo into --runs/..")
    ap.add_argument("--out", default="runs/analysis")
    args = ap.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(os.environ.get("RE_HF_REPO", "gabrielgramicelli/recovery-erosion-logs"), repo_type="dataset",
                          local_dir=str(Path(args.runs).parent), allow_patterns=["runs/**"], token=os.environ.get("HF_TOKEN"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(Path(args.runs))
    if not runs:
        say("# Recovery erosion — summary\n\nNo runs with both training steps and evals were found.")
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        return
    run_list = ", ".join(f"{k}(steps={v['steps'][-1]['step']})" for k, v in runs.items())
    say(f"# Recovery erosion — summary\n\nRuns: {run_list}\n")
    plot_curves(runs, out)
    say(f"Figure: {out / 'curves.png'}\n")
    erosion_test(runs)
    ordering_test(runs)
    dose_response(runs)
    causal_test(runs)
    null_report(runs)
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
