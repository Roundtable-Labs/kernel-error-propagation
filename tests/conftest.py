from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

WORDS = ["<unk>", "the", "capital", "of", "France", "is", "Paris"]


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Two-layer random Qwen3 with a word tokenizer, saved to disk.

    Boots through the same adapter as the real model in well under a second
    on CPU, with no download.
    """
    path: Path = tmp_path_factory.mktemp("tiny-qwen3")
    _ = torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(WORDS),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )
    Qwen3ForCausalLM(config).save_pretrained(path)
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token=WORDS[0]))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token=WORDS[0]).save_pretrained(
        path
    )
    return str(path)
