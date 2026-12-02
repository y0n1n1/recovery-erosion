import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rerosion.data import calibration_specs, pick_bands, split_specs
from rerosion.maze import Maze, MazeEpisode
from rerosion.prompts import format_move
from rerosion.replay import ReplayBuffer
from rerosion.rollout import ChatFormat, HFGenerator, run_episodes
from rerosion.train import masked_token_logprobs, micro_batches

BANDS = json.load(open("config/bands_default.json"))["bands"]


def test_split_seeds_disjoint():
    seen = set()
    for split in ("train", "eval", "showcase"):
        seeds = {s.maze_seed for s in split_specs(split, BANDS)}
        assert not seeds & seen
        seen |= seeds
    assert not {s.maze_seed for _, s in calibration_specs(100)} & seen


def test_pick_bands_distinct():
    bands = pick_bands({i: v for i, v in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])})
    assert len({b["level"] for b in bands}) == 5 and [b["band"] for b in bands] == list(range(5))


def test_rollout_tokens_match_chat_template(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    fmt = ChatFormat(tok)
    ids = fmt.first_prompt("OBS")
    text = tok.decode(ids)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    full = tok.decode(ids + fmt.encode("<move>UP</move>") + fmt.next_turn("OBS2"))
    assert "<move>UP</move><|im_end|>\n<|im_start|>user\nOBS2<|im_end|>\n<|im_start|>assistant\n" in full


def test_rollout_injection_and_masks(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    fmt = ChatFormat(tok)
    gen = HFGenerator(model, tok, batch_size=8)
    specs = split_specs("eval", BANDS, 1)
    eps = run_episodes(gen, fmt, specs, max_new_tokens=8, temperature=1.0, inject_first_move=True)
    for ep in eps:
        assert len(ep.token_ids) == len(ep.assistant_mask)
        assert ep.env.mistakes[0] and ep.injected_turn == 1 and ep.texts[0].startswith("<move>")
        assert len(ep.env.actions) == ep.env.turn_budget or ep.reward == 1
        assert ep.env.turn_budget == ep.env.maze.max_turns + 2
        trained = tok.decode([t for t, m in zip(ep.token_ids, ep.assistant_mask) if m])
        assert "Position:" not in trained and "<move>" + ep.env.actions[0] not in trained[:20]


def test_masked_logprobs_match_full_forward(tiny_model_dir):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    seqs = [[1, 2, 3, 4, 5], [6, 7, 8]]
    masks = [[0, 0, 1, 1, 0], [0, 1, 1]]
    lps = masked_token_logprobs(model, seqs, masks, pad_id=0)
    with torch.no_grad():
        ref = model(torch.tensor([seqs[0]])).logits.log_softmax(-1)[0]
    assert torch.allclose(lps[0].detach(), torch.stack([ref[1, 3], ref[2, 4]]), atol=1e-4)
    assert [len(x) for x in lps] == [2, 2]


def test_micro_batches_respect_budget():
    items = [{"token_ids": [0] * n} for n in (10, 50, 20, 90, 30)]
    batches = list(micro_batches(items, 100))
    assert sum(len(b) for b in batches) == 5
    assert all(max(len(i["token_ids"]) for i in b) * len(b) <= 100 for b in batches)


def test_replay_policies():
    spec = split_specs("eval", BANDS, 1)[0]

    class E:  # minimal episode stand-in
        def __init__(self, reward, mistake, seed):
            self.env = MazeEpisode(Maze(spec)); self.env.reward = reward; self.env.mistakes = [mistake]
            self.reward, self.token_ids, self.assistant_mask = reward, [1], [1]
            self.spec = type("S", (), {"maze_seed": seed})
    eps = [E(1, True, 1), E(1, False, 2), E(0, True, 3)]
    rb, sb, nb = ReplayBuffer("recovery", 10), ReplayBuffer("success", 10), ReplayBuffer("none", 10)
    for b in (rb, sb, nb):
        b.add(eps)
    assert (len(rb), len(sb), len(nb)) == (1, 2, 0)
    assert nb.sample(4, random.Random(0)) == [] and len(sb.sample(16, random.Random(0))) == 16
    capped = ReplayBuffer("success", 1)
    capped.add(eps)
    assert len(capped) == 1 and capped.items[0]["maze_seed"] == 2
