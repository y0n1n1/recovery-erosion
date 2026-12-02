import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
TINY_DIR = Path(__file__).resolve().parent / ".tiny-qwen3"


def make_tiny_model(path: Path = TINY_DIR) -> Path:
    """Random 2-layer Qwen3 with the real Qwen3-0.6B tokenizer and chat template (CPU tests)."""
    if (path / "config.json").exists():
        return path
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    Qwen3ForCausalLM(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_model_dir():
    return make_tiny_model()
