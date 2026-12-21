"""
Tests for the GSM8K dataset preparation script's row-level env_class.

Run with:
uv run --isolated --extra skyrl-train --extra dev pytest tests/train/dataset/test_gsm8k_dataset_script.py
"""

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "train" / "gsm8k" / "gsm8k_dataset.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("gsm8k_dataset_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_map_fn_writes_requested_env_class():
    module = _load_script()
    example = {"question": "What is 3 + 5?", "answer": "3 + 5 = 8\n#### 8"}
    row = module.make_map_fn("train", "gsm8k_multi_reward")(example, 0)
    assert row["env_class"] == "gsm8k_multi_reward"
    assert row["reward_spec"]["ground_truth"] == "8"


def test_make_map_fn_defaults_to_gsm8k():
    module = _load_script()
    example = {"question": "What is 3 + 5?", "answer": "3 + 5 = 8\n#### 8"}
    row = module.make_map_fn("train")(example, 0)
    assert row["env_class"] == "gsm8k"
