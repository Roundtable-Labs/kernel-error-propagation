"""No model, no GPU.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

from pathlib import Path

import pytest

from kep.capture import CONFIGS, capture_all


def test_repeat_is_baseline_under_another_name():
    assert CONFIGS["repeat"].model_copy(update={"name": "baseline"}) == (
        CONFIGS["baseline"]
    )


def test_duplicate_config_names_are_rejected_before_any_model_boots(tmp_path: Path):
    cfg = CONFIGS["ref"]
    with pytest.raises(ValueError, match="ref"):
        capture_all("unused", "prompt", tmp_path, [cfg, cfg], "cpu")
