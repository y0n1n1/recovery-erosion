import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rerosion.data import split_specs
from rerosion.maze import Maze, MazeEpisode
from rerosion.prompts import format_move
from rerosion.replay import ReplayBuffer
from rerosion.rollout import ChatFormat, run_episodes
from rerosion.train import grpo_update, load_checkpoint, load_config, save_checkpoint

BANDS = json.load(open("config/bands_default.json"))["bands"]


class ScriptedGenerator:
    """Mirrors the rollout's envs. Episode k: k%4==0 emits garbage (fails), k%4==2 makes one mistake then
    plays optimally (a recovery), others play optimally."""

    def __init__(self, fmt, specs):
        self.fmt = fmt
        self.envs = [MazeEpisode(Maze(s)) for s in specs]

    def generate(self, prompts, max_new_tokens, temperature):
        active = [(k, env) for k, env in enumerate(self.envs) if not env.done]
        assert len(active) == len(prompts)
        outs = []
        for k, env in active:
            if k % 4 == 0:
                move = None
            elif k % 4 == 2 and not env.actions:
                move = env.maze.forced_mistake(env.pos)
            else:
                move = env.maze.optimal_move(env.pos)
            env.step(move)
            outs.append(self.fmt.encode(format_move(move) if move else "garbage"))
        return outs


def scripted_episodes(fmt):
    specs = [s for s in split_specs("eval", BANDS, 1)[3:5] for _ in range(4)]
    return run_episodes(ScriptedGenerator(fmt, specs), fmt, specs, 8, 1.0)


def test_update_changes_weights_and_replay(tiny_model_dir, tmp_path):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    fmt = ChatFormat(tok)
    eps = scripted_episodes(fmt)
    rewards = [e.reward for e in eps]
    assert 0 in rewards and 1 in rewards and any(e.env.contains_recovery for e in eps)

    cfg = load_config(["lr=1e-3", "micro_batch_tokens=4096"])
    buf = ReplayBuffer("recovery", 100)
    buf.add(eps)
    assert len(buf) == sum(e.env.contains_recovery for e in eps)
    rng = random.Random(0)
    replay = buf.sample(4, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    groups = [list(range(0, 4)), list(range(4, 8))]
    stats = grpo_update(model, opt, cfg, eps, groups, replay, tok.eos_token_id)
    assert stats["loss_replay"] > 0 and stats["n_zero_adv_groups"] == 0
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())

    save_checkpoint(tmp_path / "ck", model, opt, buf, rng, 7, 4)
    model2 = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=cfg["lr"])
    buf2, rng2 = ReplayBuffer("recovery", 100), random.Random(1)
    assert load_checkpoint(tmp_path / "ck", model2, opt2, buf2, rng2) == (7, 4)
    assert len(buf2) == len(buf) and rng2.random() == rng.random()
    assert all(torch.equal(v, model2.state_dict()[k]) for k, v in model.state_dict().items())
