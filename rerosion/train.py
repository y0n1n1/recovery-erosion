"""GRPO (Dr. GRPO: mean-centred advantage, no std norm, no KL) with an optional replay NLL term.

python -m rerosion.train --arm A --seed 0 [--bands config/bands.json] [--set key=value ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import random
import shutil
import signal
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml

from .data import load_bands, split_specs
from .evaluate import evaluate
from .logging_hf import RunLogger
from .maze import GEN_VERSION
from .replay import ReplayBuffer
from .rollout import ChatFormat, HFGenerator, VLLMGenerator, run_episodes

ROOT = Path(__file__).resolve().parent.parent


def load_config(overrides: list[str]) -> dict:
    cfg = yaml.safe_load((ROOT / "config/base.yaml").read_text())
    for kv in overrides:
        key, val = kv.split("=", 1)
        assert key in cfg, f"unknown config key {key}"
        if isinstance(cfg[key], str):  # keep raw: YAML would read "17:45" as the integer 1065
            cfg[key] = val
            continue
        val = yaml.safe_load(val)
        if isinstance(cfg[key], float) and isinstance(val, (str, int)):  # YAML reads "1e-6" as a string
            val = float(val)
        cfg[key] = val
    return cfg


def arm_replay_policy(arm: str) -> str:
    return yaml.safe_load((ROOT / "config/arms.yaml").read_text())["arms"][arm]


def deadline_ts(hhmm: str | None, tz: str) -> float:
    if not hhmm or hhmm in ("null", "none"):
        return float("inf")
    now = dt.datetime.now(ZoneInfo(tz))
    h, m = map(int, str(hhmm).split(":"))
    target = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if target <= now - dt.timedelta(hours=12):  # deadline given for a time that already passed long ago today
        target += dt.timedelta(days=1)
    return target.timestamp()


def build_policy(cfg: dict, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    # fp32 master weights: lr 1e-6 updates are below bf16 resolution. Compute runs under bf16 autocast.
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    return model, tok


def try_vllm(cfg: dict, seed: int) -> VLLMGenerator | None:
    """vLLM engine if the backend allows it and it starts; None means use HF generate."""
    if cfg["backend"] == "hf" or not torch.cuda.is_available():
        return None
    try:
        return VLLMGenerator(cfg["model"], seed, cfg["vllm_gpu_memory_utilization"], cfg["max_model_len"])
    except Exception as e:  # noqa: BLE001
        if cfg["backend"] == "vllm":
            raise
        print(f"[train] vLLM unavailable ({type(e).__name__}: {e}); falling back to HF generate", flush=True)
        return None


def masked_token_logprobs(model, seqs: list[list[int]], masks: list[list[int]], pad_id: int) -> list[torch.Tensor]:
    """Log-probs of the masked (assistant) tokens of each sequence. lm_head runs only on those positions."""
    dev = next(model.parameters()).device
    width = max(map(len, seqs))
    ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in seqs], device=dev)
    attn = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=dev)
    tmask = torch.tensor([m + [0] * (width - len(m)) for m in masks], device=dev, dtype=torch.bool)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        hidden = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        sel = tmask[:, 1:]
        logits = model.lm_head(hidden[:, :-1][sel]).float()
    logp = logits.log_softmax(-1).gather(-1, ids[:, 1:][sel].unsqueeze(-1)).squeeze(-1)
    return list(logp.split(sel.sum(1).tolist()))


def micro_batches(items: list, token_budget: int):
    """Groups items (sorted by length) so padded batch size stays under token_budget."""
    items = sorted(items, key=lambda it: len(it["token_ids"]))
    batch, width = [], 0
    for it in items:
        w = max(width, len(it["token_ids"]))
        if batch and w * (len(batch) + 1) > token_budget:
            yield batch
            batch, w = [], len(it["token_ids"])
        batch.append(it)
        width = w
    if batch:
        yield batch


def grpo_update(model, opt, cfg, episodes, groups, replay_items, pad_id) -> dict:
    """One on-policy optimizer step. Zero-advantage groups carry no gradient and are skipped."""
    pg_items, n_zero = [], 0
    for g in groups:
        rewards = [episodes[i].reward for i in g]
        mean = sum(rewards) / len(rewards)
        if all(r == rewards[0] for r in rewards):
            n_zero += 1
            continue
        pg_items += [{"token_ids": episodes[i].token_ids, "assistant_mask": episodes[i].assistant_mask,
                      "adv": episodes[i].reward - mean} for i in g]
    n_pg_tok = sum(sum(it["assistant_mask"]) for it in pg_items)
    n_rp_tok = sum(sum(it["assistant_mask"]) for it in replay_items)
    stats = {"n_zero_adv_groups": n_zero, "loss_pg": 0.0, "loss_replay": 0.0}
    if n_pg_tok == 0 and n_rp_tok == 0:
        return stats

    opt.zero_grad(set_to_none=True)
    eps = cfg["clip_eps"]
    for kind, items, n_tok in (("pg", pg_items, n_pg_tok), ("replay", replay_items, n_rp_tok)):
        if n_tok == 0:
            continue
        for mb in micro_batches(items, cfg["micro_batch_tokens"]):
            logps = masked_token_logprobs(model, [it["token_ids"] for it in mb], [it["assistant_mask"] for it in mb], pad_id)
            if kind == "pg":
                loss = 0.0
                for it, lp in zip(mb, logps):
                    # Single on-policy step: old logp == current logp, so the ratio is 1 and the clip is inactive.
                    ratio = torch.exp(lp - lp.detach())
                    a = it["adv"]
                    loss = loss - torch.min(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a).sum()
                loss = loss / n_tok
                stats["loss_pg"] += loss.item()
            else:
                loss = -torch.cat(logps).sum() / n_tok
                stats["loss_replay"] += loss.item()
                loss = cfg["replay_lambda"] * loss
            loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    opt.step()
    return stats


def save_checkpoint(path: Path, model, opt, buffer, rng, step: int, eval_samples: int) -> None:
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "buffer": buffer.state_dict(),
                "py_rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "step": step, "eval_samples": eval_samples}, tmp / "state.pt")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def load_checkpoint(path: Path, model, opt, buffer, rng) -> tuple[int, int | None]:
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    buffer.load_state_dict(state["buffer"])
    rng.setstate(state["py_rng"])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["np_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state.get("eval_samples")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bands", default=str(ROOT / "config/bands.json"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args(argv)

    cfg = load_config(args.overrides)
    run_id = args.run_id or f"{args.arm}_s{args.seed}"
    bands = load_bands(args.bands)
    deadline = deadline_ts(cfg["deadline"], cfg["timezone"])
    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger = RunLogger(ROOT / cfg["log_root"], run_id)
    ckpt = ROOT / cfg["ckpt_root"] / run_id
    generator = try_vllm(cfg, args.seed)  # vLLM claims its GPU memory before the policy loads
    model, tok = build_policy(cfg, device)
    generator = generator or HFGenerator(model, tok, cfg["hf_gen_batch_size"])
    fmt = ChatFormat(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    buffer = ReplayBuffer(arm_replay_policy(args.arm), cfg["replay_capacity"])
    eval_samples = cfg["eval_samples"]

    step = 0
    if (ckpt / "state.pt").exists():
        step, saved_samples = load_checkpoint(ckpt, model, opt, buffer, rng)
        eval_samples = saved_samples or eval_samples
        generator.sync_weights(model)
        print(f"[train] resumed {run_id} from step {step}", flush=True)
    print(f"[train] {run_id} backend={generator.name} replay={buffer.policy} device={device}", flush=True)

    pool = split_specs("train", bands)
    last_eval_s, last_step_s = 0.0, 0.0

    def time_left() -> float:
        return deadline - time.time()

    def run_eval() -> None:
        nonlocal eval_samples, last_eval_s
        if time_left() < last_eval_s * 1.2:
            print(f"[train] skipping eval at step {step}: deadline too close", flush=True)
            return
        res = evaluate(generator, fmt, bands, cfg, eval_samples, run_id, step, logger)
        last_eval_s = res["seconds"]
        summary = " ".join(f"{m[0]}{b}={r:.2f}" for (m, b), r in sorted(res["rates"].items()))
        print(f"[eval] {run_id} step={step} {res['seconds']:.0f}s samples={eval_samples} {summary}", flush=True)
        if res["seconds"] > cfg["eval_max_seconds"] and eval_samples > cfg["eval_samples_min"]:
            eval_samples = cfg["eval_samples_min"]
            logger.write("events", {"run_id": run_id, "step": step, "event": "eval_samples_reduced",
                                    "eval_samples": eval_samples, "eval_seconds": res["seconds"]})
        logger.push()

    if step == 0:
        run_eval()

    while step < cfg["max_steps"] and not stop["flag"] and time_left() > last_step_s * 1.2:
        t0 = time.time()
        specs = [rng.choice(pool) for _ in range(cfg["mazes_per_step"])]
        flat = [s for s in specs for _ in range(cfg["group_size"])]
        episodes = run_episodes(generator, fmt, flat, cfg["max_new_tokens"], cfg["temperature"])
        groups = [list(range(i * cfg["group_size"], (i + 1) * cfg["group_size"])) for i in range(len(specs))]
        replay_items = buffer.sample(cfg["replay_batch"], rng)
        stats = grpo_update(model, opt, cfg, episodes, groups, replay_items, pad_id)
        generator.sync_weights(model)
        buffer.add(episodes)
        step += 1
        last_step_s = time.time() - t0
        logger.write("train_steps", {"run_id": run_id, "arm": args.arm, "seed": args.seed, "step": step,
                                     "wall_time": time.time(), "step_time_s": last_step_s,
                                     "buffer_size": len(buffer), "n_replayed": len(replay_items), "lr": cfg["lr"],
                                     "backend": generator.name, **stats, **episode_stats(episodes, bands)})
        logger.write("train_episodes", [{"run_id": run_id, "step": step, "gen_version": GEN_VERSION, **ep.summary()}
                                        for ep in episodes])
        print(f"[train] {run_id} step={step} {last_step_s:.1f}s reward={np.mean([e.reward for e in episodes]):.3f} "
              f"buffer={len(buffer)} pg={stats['loss_pg']:.4f} rp={stats['loss_replay']:.4f}", flush=True)
        if step % cfg["eval_every"] == 0:
            run_eval()
        if step % cfg["ckpt_every"] == 0:
            try:
                save_checkpoint(ckpt, model, opt, buffer, rng, step, eval_samples)
            except Exception as e:  # noqa: BLE001  (e.g. disk full: keep training, lose only resumability)
                print(f"[train] checkpoint failed: {e}", flush=True)

    reason = "signal" if stop["flag"] else ("deadline" if step < cfg["max_steps"] else "max_steps")
    logger.write("events", {"run_id": run_id, "step": step, "event": "stopped", "reason": reason, "wall_time": time.time()})
    logger.push()
    print(f"STOPPED {run_id} step={step} reason={reason}", flush=True)


def episode_stats(episodes, bands) -> dict:
    out = {"mean_reward": float(np.mean([e.reward for e in episodes])), "reward_by_band": {},
           "frac_success_with_recovery_by_band": {}}
    for b in [b["band"] for b in bands]:
        eps = [e for e in episodes if e.spec.band == b]
        succ = [e for e in eps if e.reward == 1]
        out["reward_by_band"][b] = float(np.mean([e.reward for e in eps])) if eps else None
        out["frac_success_with_recovery_by_band"][b] = (
            float(np.mean([e.env.contains_recovery for e in succ])) if succ else None)
    succ = [e for e in episodes if e.reward == 1]
    out["frac_success_with_recovery"] = float(np.mean([e.env.contains_recovery for e in succ])) if succ else None
    return out


if __name__ == "__main__":
    main()
