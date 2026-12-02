"""Batched multi-turn maze rollouts at the token level.

Each episode is kept as one token sequence (prompt + observations + model outputs) with an
assistant mask, so training scores exactly the tokens the policy sampled; no re-templating.
Assumes a ChatML chat template (Qwen3).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

from .maze import Maze, MazeEpisode, MazeSpec
from .prompts import SYSTEM_PROMPT, format_move, format_observation, parse_move


@dataclass
class Episode:
    spec: MazeSpec
    env: MazeEpisode
    token_ids: list[int] = field(default_factory=list)
    assistant_mask: list[int] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    injected_turn: int | None = None

    @property
    def reward(self) -> int:
        return self.env.reward

    def summary(self) -> dict:
        return {"maze_seed": self.spec.maze_seed, "band": self.spec.band, "actions": self.env.actions,
                "mistakes": [int(m) for m in self.env.mistakes], "positions": [list(p) for p in self.env.positions],
                "reward": self.reward, "n_turns": len(self.env.actions)}


class ChatFormat:
    """Token pieces of the ChatML conversation, derived once from the tokenizer's chat template."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        probe = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "@@OBS@@"}],
            add_generation_prompt=True, tokenize=False, enable_thinking=False)
        self.prefix, after = probe.split("@@OBS@@")
        # `after` = "<|im_end|>\n" + generation header (e.g. "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.user_close_and_header = after
        self.end_ids = {i for i in (tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id) if i is not None}

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def first_prompt(self, obs: str) -> list[int]:
        return self.encode(self.prefix + obs + self.user_close_and_header)

    def next_turn(self, obs: str) -> list[int]:
        return self.encode("<|im_end|>\n<|im_start|>user\n" + obs + self.user_close_and_header)

    def strip_end(self, ids: list[int]) -> list[int]:
        while ids and ids[-1] in self.end_ids:
            ids = ids[:-1]
        return ids


class HFGenerator:
    """Sampling with HF `generate`. Used on CPU and as the GPU fallback when vLLM is unavailable."""

    name = "hf"

    def __init__(self, model, tokenizer, batch_size: int = 64):
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new_tokens: int, temperature: float) -> list[list[int]]:
        out = []
        dev = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i:i + self.batch_size]
            width = max(map(len, chunk))
            ids = torch.tensor([[self.pad_id] * (width - len(p)) + p for p in chunk], device=dev)
            attn = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in chunk], device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                gen = self.model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                                          do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                                          pad_token_id=self.pad_id)
            out.extend(row[width:].tolist() for row in gen)
        self.model.train(was_training)
        return out

    def sync_weights(self, model) -> None:
        self.model = model


class VLLMGenerator:
    """Colocated vLLM engine on the training GPU; weights reloaded from the HF policy every step."""

    name = "vllm"

    def __init__(self, model_name: str, seed: int, gpu_memory_utilization: float, max_model_len: int):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM
        self.llm = LLM(model=model_name, seed=seed, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, enable_prefix_caching=True,
                       enforce_eager=True)  # no torch.compile/CUDA graphs: fewer toolchain deps, faster start

    def generate(self, prompts: list[list[int]], max_new_tokens: int, temperature: float) -> list[list[int]]:
        from vllm import SamplingParams, TokensPrompt
        sp = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outs]

    def sync_weights(self, model) -> None:
        weights = [(k, v.detach().to(torch.bfloat16)) for k, v in model.state_dict().items()]
        try:
            target = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            target.load_weights(weights)
        except AttributeError:
            self.llm.collective_rpc(lambda worker: worker.model_runner.model.load_weights(weights))
        self.llm.reset_prefix_cache()


def run_episodes(generator, fmt: ChatFormat, specs: list[MazeSpec], max_new_tokens: int, temperature: float,
                 inject_first_move: bool = False) -> list[Episode]:
    """Roll out one episode per spec (repeat specs for groups). Injection forces a mistake at turn 1."""
    episodes = []
    for spec in specs:
        env = MazeEpisode(Maze(spec), extra_turns=2 if inject_first_move else 0)
        ep = Episode(spec, env)
        ep.token_ids = fmt.first_prompt(format_observation(env))
        ep.assistant_mask = [0] * len(ep.token_ids)
        if inject_first_move:
            forced = env.maze.forced_mistake(env.pos)
            text = format_move(forced)
            _append(ep, fmt.encode(text), trainable=False)
            ep.texts.append(text)
            ep.injected_turn = 1
            env.step(forced)
            if not env.done:
                _append(ep, fmt.next_turn(format_observation(env)), trainable=False)
        episodes.append(ep)

    active = [ep for ep in episodes if not ep.env.done]
    while active:
        gens = generator.generate([ep.token_ids for ep in active], max_new_tokens, temperature)
        for ep, gen in zip(active, gens):
            gen = fmt.strip_end(gen)
            text = fmt.tok.decode(gen, skip_special_tokens=True)
            _append(ep, gen, trainable=True)
            ep.texts.append(text)
            ep.env.step(parse_move(text))
            if not ep.env.done:
                _append(ep, fmt.next_turn(format_observation(ep.env)), trainable=False)
        active = [ep for ep in active if not ep.env.done]
    return episodes


def _append(ep: Episode, ids: list[int], trainable: bool) -> None:
    ep.token_ids.extend(ids)
    ep.assistant_mask.extend([int(trainable)] * len(ids))
