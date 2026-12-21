"""
Test for token-level rewards support in RayPPOTrainer.postprocess_generator_output method.

Run with:
uv run --isolated --extra dev pytest tests/train/test_generator_postprocess.py
"""

from unittest.mock import MagicMock

import pytest

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.generators.base import GeneratorOutput
from skyrl.train.trainer import RayPPOTrainer


class DummyDataset:
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return "dummy"

    def collate_fn(self, batch):
        return batch


def create_config(batch_size):
    cfg = SkyRLTrainConfig()
    cfg.trainer.train_batch_size = batch_size
    cfg.trainer.eval_batch_size = batch_size
    cfg.trainer.resume_mode = "none"
    cfg.trainer.seed = 42
    cfg.trainer.epochs = 1
    cfg.generator.n_samples_per_prompt = 1
    return cfg


def test_response_level_rewards():
    """Test postprocess_generator_output with response-level rewards (List[float])."""

    # Test length=1
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2]],
        "response_ids": [[3, 4, 5]],
        "rewards": [1.0],  # Response-level reward
        "loss_masks": [[1, 1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1"])
    assert result_uids == ["uid1"]

    # Verify conversion to per-token rewards
    assert result["rewards"] == [[0.0, 0.0, 1.0]]

    # Test length=2
    config = create_config(2)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2], [3, 4]],
        "response_ids": [[5, 6], [7, 8, 9]],
        "rewards": [1.0, 0.5],  # Response-level rewards
        "loss_masks": [[1, 1], [1, 1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1", "uid2"])
    assert result_uids == ["uid1", "uid2"]

    # Verify conversion to per-token rewards
    assert result["rewards"] == [[0.0, 1.0], [0.0, 0.0, 0.5]]


def test_token_level_rewards():
    """Test postprocess_generator_output with token-level rewards (List[List[float]])."""

    # Test length=1
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    per_token_rewards = [[0.1, 0.2, 0.3]]
    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2]],
        "response_ids": [[3, 4, 5]],
        "rewards": per_token_rewards,  # Token-level rewards
        "loss_masks": [[1, 1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1"])
    assert result_uids == ["uid1"]

    # Verify token-level rewards are unchanged
    assert result["rewards"] == per_token_rewards

    # Test length=2
    config = create_config(2)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    per_token_rewards = [[0.1, 0.3], [0.2, 0.1, 0.1]]
    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2], [3, 4]],
        "response_ids": [[5, 6], [7, 8, 9]],
        "rewards": per_token_rewards,  # Token-level rewards
        "loss_masks": [[1, 1], [1, 1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1", "uid2"])
    assert result_uids == ["uid1", "uid2"]

    # Verify token-level rewards are unchanged
    assert result["rewards"] == per_token_rewards


def test_postprocess_metrics_over_superset():
    """Reward metrics are computed over metrics_generator_output (a superset), while the per-token /
    conversion applies only to the training generator_output. This backs the fully-async
    sample_full_batch path including dropped groups in reward metrics for comparability."""
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    # Trained (kept) output: a single trajectory with reward 1.0.
    train_go: GeneratorOutput = {
        "prompt_token_ids": [[1]],
        "response_ids": [[3, 4]],
        "rewards": [1.0],
        "loss_masks": [[1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }
    # Metrics (union) output: the kept trajectory (1.0) plus two dropped ones (0.0, 0.0).
    metrics_go: GeneratorOutput = {
        "prompt_token_ids": [[1], [1], [1]],
        "response_ids": [[3, 4], [5], [6]],
        "rewards": [1.0, 0.0, 0.0],
        "loss_masks": [[1, 1], [1], [1]],
        "stop_reasons": ["stop", "stop", "stop"],
        "rollout_metrics": None,
    }

    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(
        train_go, ["u1"], metrics_generator_output=metrics_go, metrics_uids=["u1", "u2", "u3"]
    )

    # Conversion applies to the training output only (one trajectory -> per-token rewards).
    assert result["rewards"] == [[0.0, 1.0]]
    # Reward metrics are over the union of 3 trajectories / 3 uids.
    assert abs(trainer.all_metrics["reward/avg_raw_reward"] - (1.0 / 3)) < 1e-9
    assert abs(trainer.all_metrics["reward/avg_pass_at_1"] - (1.0 / 3)) < 1e-9

    # Sanity: without the superset, metrics reflect only the trained output.
    trainer.all_metrics = {}
    trainer.postprocess_generator_output(
        {
            "prompt_token_ids": [[1]],
            "response_ids": [[3, 4]],
            "rewards": [1.0],
            "loss_masks": [[1, 1]],
            "stop_reasons": ["stop"],
            "rollout_metrics": None,
        },
        ["u1"],
    )
    assert trainer.all_metrics["reward/avg_raw_reward"] == 1.0


def _make_trainer(config):
    return RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )


def test_gdpo_requires_reward_components():
    """GDPO fails closed when the environment reports no per-channel rewards."""
    config = create_config(1)
    config.trainer.algorithm.advantage_estimator = "gdpo"
    trainer = _make_trainer(config)

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2]],
        "response_ids": [[3, 4, 5]],
        "rewards": [1.0],
        "loss_masks": [[1, 1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }
    with pytest.raises(ValueError, match="reward_components"):
        trainer.postprocess_generator_output(generator_output, ["uid1"])

    # Other estimators are unaffected by missing components.
    config.trainer.algorithm.advantage_estimator = "grpo"
    result, _ = _make_trainer(config).postprocess_generator_output(generator_output, ["uid1"])
    assert result["rewards"] == [[0.0, 0.0, 1.0]]


def test_gdpo_per_channel_metrics():
    """Per-channel reward metrics are reported alongside the summed-reward metrics."""
    config = create_config(2)
    config.trainer.algorithm.advantage_estimator = "gdpo"
    trainer = _make_trainer(config)

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1], [2]],
        "response_ids": [[3, 4], [5, 6]],
        "rewards": [1.0, 1.0],
        "loss_masks": [[1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
        "reward_components": [
            {"correct": 1.0, "format": -1.0},
            {"correct": 0.0, "format": 1.0},
        ],
    }
    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(generator_output, ["u1", "u2"])

    assert result["rewards"] == [[0.0, 1.0], [0.0, 1.0]]
    # Summed-reward metrics see both trajectories at reward 1.0.
    assert trainer.all_metrics["reward/avg_raw_reward"] == 1.0
    # Each channel fires on exactly one of the two trajectories. mean_positive_reward is the
    # mean of max(reward, 0) over all rows, so the negative format value is clipped to 0.
    for name in ("correct", "format"):
        assert trainer.all_metrics[f"reward/{name}/avg_pass_at_1"] == 0.5
        assert trainer.all_metrics[f"reward/{name}/mean_positive_reward"] == 0.5
    assert trainer.all_metrics["reward/correct/avg_raw_reward"] == 0.5
    assert trainer.all_metrics["reward/format/avg_raw_reward"] == 0.0


def test_zero_variance_filter_applies_to_token_level_rewards():
    """The non-batched generator emits token-level rewards; filtering must still run."""
    config = create_config(4)
    config.trainer.algorithm.zero_variance_filter = True
    trainer = _make_trainer(config)

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1]] * 4,
        "response_ids": [[3, 4]] * 4,
        # Group a: flat summed reward (1, 1) -> drop. Group b: (1, 0) -> keep.
        "rewards": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]],
        "loss_masks": [[1, 1]] * 4,
        "stop_reasons": ["stop"] * 4,
        "rollout_metrics": None,
    }
    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(generator_output, ["a", "a", "b", "b"])

    assert result["loss_masks"] == [[0, 0], [0, 0], [1, 1], [1, 1]]
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 1
    # Token-level rewards pass through unchanged.
    assert result["rewards"] == [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]]


def test_zero_variance_filter_gdpo_token_level_components():
    """GDPO channel-aware filtering also runs on the token-level (non-batched) path."""
    config = create_config(4)
    config.trainer.algorithm.advantage_estimator = "gdpo"
    config.trainer.algorithm.zero_variance_filter = True
    trainer = _make_trainer(config)

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1]] * 4,
        "response_ids": [[3, 4]] * 4,
        "rewards": [[0.0, 1.0], [0.0, 1.0], [0.0, 2.0], [0.0, 2.0]],
        "loss_masks": [[1, 1]] * 4,
        "stop_reasons": ["stop"] * 4,
        "rollout_metrics": None,
        "reward_components": [
            # Group a: flat sum, channels vary -> keep.
            {"correct": 1.0, "format": 0.0},
            {"correct": 0.0, "format": 1.0},
            # Group b: every channel flat -> drop.
            {"correct": 1.0, "format": 1.0},
            {"correct": 1.0, "format": 1.0},
        ],
    }
    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(generator_output, ["a", "a", "b", "b"])

    assert result["loss_masks"] == [[1, 1], [1, 1], [0, 0], [0, 0]]
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 1


def test_zero_variance_filter_step_wise_uses_last_step():
    """Step-wise filtering decides on last-step rows and drops every step of a filtered group."""
    config = create_config(8)
    config.generator.step_wise_trajectories = True
    config.trainer.algorithm.zero_variance_filter = True
    trainer = _make_trainer(config)

    # Rows 0-3: group a (two samples, two steps each), flat last-step reward -> drop all steps.
    # Rows 4-7: group b, varying last-step reward -> keep all steps.
    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1]] * 8,
        "response_ids": [[3, 4]] * 8,
        "rewards": [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        "loss_masks": [[1, 1]] * 8,
        "stop_reasons": ["stop"] * 8,
        "rollout_metrics": None,
        "is_last_step": [False, True, False, True, False, True, False, True],
    }
    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(generator_output, ["a", "a", "a", "a", "b", "b", "b", "b"])

    assert result["loss_masks"] == [[0, 0]] * 4 + [[1, 1]] * 4
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 1
