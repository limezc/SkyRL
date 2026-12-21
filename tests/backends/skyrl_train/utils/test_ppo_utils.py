"""
Run with:
uv run --isolated --extra dev pytest tests/backends/skyrl_train/utils/test_ppo_utils.py
"""

import math

import numpy as np
import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.utils.loss_normalization import (
    MinibatchLossNormalization,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    AdaptiveKLController,
    AdvantageEstimatorRegistry,
    FixedKLController,
    PolicyLossRegistry,
    apply_loss_reduction_to_advantages_minibatch,
    compute_advantages_and_returns,
    compute_approx_kl,
    compute_gae_advantage_return,
    compute_gdpo_outcome_advantage,
    compute_grpo_outcome_advantage,
    compute_maxrl_advantage,
    compute_reinforce_plus_plus_outcome_advantage,
    compute_rloo_outcome_advantage,
    reduce_loss,
    register_advantage_estimator,
    register_policy_loss,
)
from skyrl.backends.skyrl_train.utils.torch_utils import masked_mean
from skyrl.train.config import AlgorithmConfig


@pytest.fixture(scope="module", autouse=True)
def shutdown_hook():
    yield
    # repopulate registries after this module finishes
    PolicyLossRegistry.repopulate_registry()
    AdvantageEstimatorRegistry.repopulate_registry()


@pytest.fixture
def dummy_data():
    log_probs = torch.tensor([[0.2, 0.3, 0.5]])
    log_probs_base = torch.tensor([[0.1, 0.2, 0.4]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])  # last value masked out
    return log_probs, log_probs_base, mask


@pytest.fixture
def advantage_test_data():
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    values = torch.tensor([[0.5, 1.0, 1.5]])
    response_mask = torch.tensor([[1.0, 1.0, 1.0]])
    index = np.array(["0", "0", "0"])
    return rewards, values, response_mask, index


def test_compute_approx_kl(dummy_data):
    log_probs, log_probs_base, mask = dummy_data
    kl = compute_approx_kl(log_probs, log_probs_base, mask, kl_estimator_type="k1")

    expected_kl = (log_probs - log_probs_base) * mask
    assert torch.allclose(kl, expected_kl), "KL approximation should be log-prob diff masked"

    kl_abs = compute_approx_kl(log_probs, log_probs_base, mask, kl_estimator_type="abs")
    expected_abs = (log_probs - log_probs_base).abs() * mask
    assert torch.allclose(kl_abs, expected_abs), "KL approximation should be abs(log-prob diff) masked"

    kl_k2 = compute_approx_kl(log_probs, log_probs_base, mask, kl_estimator_type="k2")
    expected_k2 = 0.5 * (log_probs - log_probs_base).square() * mask
    assert torch.allclose(kl_k2, expected_k2, atol=1e-4), "k2 estimator is not correct"

    kl_k3 = compute_approx_kl(log_probs, log_probs_base, mask, kl_estimator_type="k3")
    log_ratio = log_probs - log_probs_base
    expected_k3 = (torch.exp(-log_ratio) - 1 + log_ratio) * mask
    assert torch.allclose(kl_k3, expected_k3, atol=1e-4), "k3 estimator is not correct"


@pytest.mark.parametrize("kl_estimator_type", ["k1", "k2", "k3", "abs"])
def test_compute_approx_kl_applies_loss_mask(kl_estimator_type: str) -> None:
    """Scales kept positions; masked positions become 0.0, even when their inputs are nan/inf."""
    log_probs = torch.tensor([[0.2, 0.3, 0.5, 0.7]])
    # Position 3: nan input + mask=0.0; assertions below check the nan doesn't leak
    log_probs_base = torch.tensor([[0.1, 0.2, 0.4, float("nan")]])
    mask = torch.tensor([[1.0, 0.5, 0.25, 0.0]])

    kld = compute_approx_kl(log_probs, log_probs_base, mask, kl_estimator_type=kl_estimator_type)

    # A masked position must contribute nothing, even when its input is non-finite
    assert torch.isfinite(kld).all(), f"{kl_estimator_type}: kld leaked non-finite values: {kld}"
    assert kld[0, 3].item() == 0.0, f"{kl_estimator_type}: masked position not zeroed"
    assert torch.isfinite(masked_mean(kld, mask)), f"{kl_estimator_type}: masked_mean is non-finite"

    # Soft-mask values scale each kept position multiplicatively
    unmasked = compute_approx_kl(log_probs, log_probs_base, None, kl_estimator_type=kl_estimator_type)
    expected_kept = unmasked[:, :3] * mask[:, :3]
    assert torch.allclose(
        kld[:, :3], expected_kept, atol=1e-6
    ), f"{kl_estimator_type}: soft mask scaling not preserved: {kld[:, :3]} vs {expected_kept}"


def test_compute_reinforce_plus_plus_outcome_advantage_returns_and_masking():
    """REINFORCE++ returns should be discounted sums with reset after EOS; advantages masked."""
    token_level_rewards = torch.tensor([[1.0, 2.0, 3.0]])
    response_mask = torch.tensor([[1.0, 1.0, 0.0]])  # EOS after second token

    adv, ret = compute_reinforce_plus_plus_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        gamma=1.0,
    )

    expected_ret = torch.tensor([[3.0, 2.0, 3.0]])

    assert ret.shape == token_level_rewards.shape
    assert torch.allclose(ret, expected_ret, atol=1e-5)
    # advantages are whitened and then masked; masked positions should be zero
    assert adv.shape == token_level_rewards.shape
    assert torch.allclose(adv * (1 - response_mask), torch.zeros_like(adv))


def test_compute_reinforce_plus_plus_outcome_advantage_gamma():
    """REINFORCE++ returns should reflect gamma discounting."""
    token_level_rewards = torch.tensor([[1.0, 2.0, 3.0]])
    response_mask = torch.ones_like(token_level_rewards)

    adv, ret = compute_reinforce_plus_plus_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        gamma=0.5,
    )

    expected_ret = torch.tensor([[2.75, 3.50, 3.00]])

    assert ret.shape == token_level_rewards.shape
    assert torch.allclose(ret, expected_ret, atol=1e-5)
    assert adv.shape == token_level_rewards.shape


def test_compute_rloo_outcome_advantage_basic():
    """RLOO should produce leave-one-out centered scores per group, broadcast across tokens."""
    # Three groups: [6.0, 3.0] -> [3.0, -3.0], [9.0, 12.0] -> [-3.0, 3.0]
    # [1.0] -> [0.0] (since there's only one response, the advantage is 0)
    token_level_rewards = torch.tensor(
        [
            [0.0, 0.0, 6.0],  # sum = 6.0, group 0
            [0.0, 0.0, 3.0],  # sum = 3.0, group 0
            [0.0, 0.0, 9.0],  # sum = 9.0, group 1
            [0.0, 0.0, 12.0],  # sum = 12.0, group 1
            [0.0, 0.0, 1.0],  # sum = 0.0, group 2
        ]
    )
    response_mask = torch.ones_like(token_level_rewards)
    index = np.array([0, 0, 1, 1, 2])

    adv, ret = compute_rloo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )

    expected = torch.tensor([3.0, -3.0, -3.0, 3.0, 0.0]).unsqueeze(-1) * response_mask

    assert adv.shape == token_level_rewards.shape
    assert torch.allclose(adv, ret), "Advantages and returns should be equal with RLOO"
    assert torch.allclose(adv, expected, atol=1e-5)


def test_compute_grpo_outcome_advantage(advantage_test_data):
    rewards, _, response_mask, index = advantage_test_data

    adv, ret = compute_grpo_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=response_mask,
        index=index,
    )

    assert adv.shape == rewards.shape
    assert ret.shape == rewards.shape
    assert torch.allclose(adv, ret), "Advantages and returns should be equal with GRPO"


def test_compute_grpo_outcome_advantage_norm_std_false():
    """Test GRPO advantage computation with grpo_norm_by_std=False."""
    # Two groups: [6.0, 3.0] mean=4.5, [9.0, 12.0] mean=10.5
    token_level_rewards = torch.tensor(
        [
            [1.0, 2.0, 3.0],  # sum = 6.0, group 0
            [1.0, 1.0, 1.0],  # sum = 3.0, group 0
            [3.0, 3.0, 3.0],  # sum = 9.0, group 1
            [4.0, 4.0, 4.0],  # sum = 12.0, group 1
        ]
    )
    response_mask = torch.ones_like(token_level_rewards)
    index = np.array([0, 0, 1, 1])

    adv, ret = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        grpo_norm_by_std=False,
    )

    # Expected: [6.0-4.5, 3.0-4.5, 9.0-10.5, 12.0-10.5] = [1.5, -1.5, -1.5, 1.5]
    expected = torch.tensor([1.5, -1.5, -1.5, 1.5]).unsqueeze(-1) * response_mask

    assert adv.shape == token_level_rewards.shape
    assert torch.allclose(adv, ret), "Advantages and returns should be equal with GRPO"
    assert torch.allclose(adv, expected, atol=1e-5), f"Expected {expected}, got {adv}"


def _gdpo_config(batch_normalize=False, reward_weights=None):
    cfg = AlgorithmConfig()
    cfg.gdpo.batch_normalize = batch_normalize
    cfg.gdpo.reward_weights = reward_weights
    return cfg


class TestComputeGDPOOutcomeAdvantage:
    """GDPO: per-channel group normalization, weighted sum, optional batch normalization."""

    @pytest.mark.parametrize("grpo_norm_by_std", [True, False])
    def test_single_channel_matches_grpo(self, grpo_norm_by_std):
        # One channel, no batch norm: GDPO must reduce exactly to GRPO on the summed reward.
        token_level_rewards = torch.tensor(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
        )
        response_mask = torch.ones_like(token_level_rewards)
        index = np.array(["a", "a", "a", "b", "b"])
        components = token_level_rewards.sum(dim=-1, keepdim=True)

        adv, ret = compute_gdpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            grpo_norm_by_std=grpo_norm_by_std,
            reward_components=components,
            reward_component_names=["correct"],
            config=_gdpo_config(batch_normalize=False),
        )
        grpo_adv, _ = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            grpo_norm_by_std=grpo_norm_by_std,
        )
        assert torch.allclose(adv, grpo_adv, atol=1e-6)
        assert torch.equal(adv, ret)

    def test_zero_variance_channel_contributes_nothing(self):
        # Channel "format" is constant within each group -> zero advantage contribution.
        components = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        index = np.array(["a", "a", "b", "b"])
        response_mask = torch.ones(4, 2)
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=response_mask,
            index=index,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=False),
        )
        single, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components[:, :1],
            response_mask=response_mask,
            index=index,
            reward_components=components[:, :1],
            reward_component_names=["correct"],
            config=_gdpo_config(batch_normalize=False),
        )
        assert torch.allclose(adv, single, atol=1e-6)

    def test_flat_sum_group_keeps_per_channel_signal(self):
        # Group "a": summed rewards are flat (1, 1) so GRPO gives zero signal, but the
        # individual channels vary. With unequal weights GDPO preserves that signal
        # (equal weights would cancel these anti-correlated channels exactly).
        components = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        index = np.array(["a", "a"])
        response_mask = torch.ones(2, 2)
        summed = components.sum(dim=-1, keepdim=True)

        grpo_adv, _ = compute_grpo_outcome_advantage(summed, response_mask, index)
        assert torch.allclose(grpo_adv, torch.zeros_like(grpo_adv))

        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=summed,
            response_mask=response_mask,
            index=index,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=False, reward_weights={"correct": 1.0, "format": 0.5}),
        )
        assert not torch.allclose(adv, torch.zeros_like(adv))
        # Row 0 leads on the heavier "correct" channel, row 1 on "format".
        assert adv[0, 0] > 0 and adv[1, 0] < 0
        assert torch.allclose(adv[0], -adv[1], atol=1e-6)

    def test_weighted_combination(self):
        components = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        index = np.array(["a", "a", "b", "b"])
        response_mask = torch.ones(4, 3)
        weights = {"correct": 2.0, "format": 0.5}
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=response_mask,
            index=index,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=False, reward_weights=weights),
        )
        eps = 1e-6
        std = torch.std(torch.tensor([1.0, 0.0]))
        a0 = 2.0 * (0.5 / (std + eps)) + 0.5 * (-0.5 / (std + eps))
        b0 = 2.0 * (0.5 / (std + eps)) + 0.5 * (0.5 / (std + eps))
        expected = torch.tensor([a0, -a0, b0, -b0]).unsqueeze(-1) * response_mask
        assert torch.allclose(adv, expected, atol=1e-6)

    def test_uneven_group_sizes(self):
        # Groups of size 3 and 2: each channel uses its own group's mean and unbiased std.
        components = torch.tensor(
            [
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
                [0.0, 1.0],
                [2.0, 3.0],
            ]
        )
        index = np.array(["a", "a", "a", "b", "b"])
        response_mask = torch.ones(5, 2)
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=response_mask,
            index=index,
            grpo_norm_by_std=True,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=False),
        )
        eps = 1e-6
        # Group a: correct mean 2 / std 1; format flat -> 0. Group b: both mean 1 / std sqrt(2).
        std_b = torch.std(torch.tensor([0.0, 2.0]))
        expected_scalars = torch.tensor(
            [
                (1.0 - 2.0) / (1.0 + eps),
                0.0,
                (3.0 - 2.0) / (1.0 + eps),
                (0.0 - 1.0) / (std_b + eps) + (1.0 - 2.0) / (std_b + eps),
                (2.0 - 1.0) / (std_b + eps) + (3.0 - 2.0) / (std_b + eps),
            ]
        )
        expected = expected_scalars.unsqueeze(-1) * response_mask
        assert torch.allclose(adv, expected, atol=1e-6)

    def test_batch_normalize_zscores_the_sum(self):
        components = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        index = np.array(["a", "a", "b", "b"])
        response_mask = torch.ones(4, 3)
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=response_mask,
            index=index,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=True),
        )
        seq_adv = adv[:, 0]
        assert torch.allclose(seq_adv.mean(), torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(seq_adv.std(), torch.tensor(1.0), atol=1e-3)

    def test_batch_normalize_excludes_pad_rows(self):
        components = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        index = np.array(["a", "a", "b", "b"])
        response_mask = torch.ones(4, 3)
        kwargs = dict(
            response_mask=response_mask,
            index=index,
            reward_components=components,
            reward_component_names=["correct", "format"],
            config=_gdpo_config(batch_normalize=True),
        )
        adv, _ = compute_gdpo_outcome_advantage(token_level_rewards=components.sum(dim=-1, keepdim=True), **kwargs)
        # Append two padding rows (copies of row 0) flagged by real_sample_mask.
        padded_components = torch.cat([components, components[:2]])
        padded_index = np.array(["a", "a", "b", "b", "pad0", "pad1"])
        real_sample_mask = torch.tensor([True, True, True, True, False, False])
        adv_padded, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=padded_components.sum(dim=-1, keepdim=True),
            response_mask=torch.ones(6, 3),
            index=padded_index,
            reward_components=padded_components,
            reward_component_names=["correct", "format"],
            real_sample_mask=real_sample_mask,
            config=_gdpo_config(batch_normalize=True),
        )
        assert torch.allclose(adv_padded[:4], adv, atol=1e-6)

    def test_single_real_row_skips_batch_norm(self):
        # Batch std is undefined with one real row; the sum must pass through without NaN.
        components = torch.tensor([[2.0, 1.0], [5.0, 5.0]])
        real_sample_mask = torch.tensor([True, False])
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=torch.ones(2, 2),
            index=np.array(["a", "pad0"]),
            reward_components=components,
            reward_component_names=["correct", "format"],
            real_sample_mask=real_sample_mask,
            config=_gdpo_config(batch_normalize=True),
        )
        assert torch.isfinite(adv).all()

    def test_singleton_group_uses_grpo_convention(self):
        # A singleton group has mean 0 / std 1, so its advantage is the raw score / (1 + eps).
        components = torch.tensor([[3.0]])
        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components,
            response_mask=torch.ones(1, 2),
            index=np.array(["x"]),
            reward_components=components,
            reward_component_names=["c"],
            config=_gdpo_config(batch_normalize=False),
        )
        assert torch.allclose(adv, torch.full((1, 2), 3.0 / (1.0 + 1e-6)), atol=1e-6)

    def test_matches_reference_formula(self):
        # Parity with the published GDPO reference (trl variant): per-channel group
        # mean/std with eps 1e-4, weighted sum, then batch mean/std with eps 1e-4.
        torch.manual_seed(0)
        num_groups, group_size, num_channels = 3, 4, 3
        components = torch.randint(0, 3, (num_groups * group_size, num_channels)).float()
        weights = torch.tensor([1.0, 0.5, 2.0])
        index = np.array([f"g{i // group_size}" for i in range(num_groups * group_size)])
        eps = 1e-4

        advs = []
        for i in range(num_channels):
            r = components[:, i]
            mean = r.view(-1, group_size).mean(dim=1).repeat_interleave(group_size)
            std = r.view(-1, group_size).std(dim=1).repeat_interleave(group_size)
            advs.append((r - mean) / (std + eps))
        pre_bn = (torch.stack(advs, dim=1) * weights).sum(dim=1)
        expected = (pre_bn - pre_bn.mean()) / (pre_bn.std() + eps)

        adv, _ = compute_gdpo_outcome_advantage(
            token_level_rewards=components.sum(dim=-1, keepdim=True),
            response_mask=torch.ones(num_groups * group_size, 2),
            index=index,
            epsilon=eps,
            grpo_norm_by_std=True,
            reward_components=components,
            reward_component_names=["a", "b", "c"],
            config=_gdpo_config(batch_normalize=True, reward_weights={"a": 1.0, "b": 0.5, "c": 2.0}),
        )
        assert torch.allclose(adv[:, 0], expected, atol=1e-5)

    def test_response_mask_broadcast(self):
        components = torch.tensor([[1.0], [0.0]])
        response_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        adv, ret = compute_gdpo_outcome_advantage(
            token_level_rewards=components,
            response_mask=response_mask,
            index=np.array(["a", "a"]),
            reward_components=components,
            reward_component_names=["c"],
            config=_gdpo_config(batch_normalize=False),
        )
        assert torch.equal(adv, adv * response_mask)
        assert torch.equal(adv, ret)

    def test_unknown_weight_name_raises(self):
        components = torch.tensor([[1.0], [0.0]])
        with pytest.raises(ValueError, match="nope"):
            compute_gdpo_outcome_advantage(
                token_level_rewards=components,
                response_mask=torch.ones(2, 1),
                index=np.array(["a", "a"]),
                reward_components=components,
                reward_component_names=["correct"],
                config=_gdpo_config(reward_weights={"nope": 1.0}),
            )

    def test_missing_components_raises(self):
        with pytest.raises(ValueError, match="reward_components"):
            compute_gdpo_outcome_advantage(
                token_level_rewards=torch.ones(2, 1),
                response_mask=torch.ones(2, 1),
                index=np.array(["a", "a"]),
                config=_gdpo_config(),
            )

    def test_registry_dispatch(self):
        components = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
        index = np.array(["a", "a", "b", "b"])
        response_mask = torch.ones(4, 1)
        adv, _ = compute_advantages_and_returns(
            token_level_rewards=components,
            response_mask=response_mask,
            index=index,
            adv_estimator="gdpo",
            config=_gdpo_config(batch_normalize=False),
            grpo_norm_by_std=True,
            reward_components=components,
            reward_component_names=["correct"],
        )
        grpo_adv, _ = compute_grpo_outcome_advantage(components, response_mask, index, grpo_norm_by_std=True)
        assert torch.allclose(adv, grpo_adv, atol=1e-6)


def test_compute_maxrl_advantage():
    # Two groups: [6.0, 3.0] mean=4.5, [9.0, 12.0] mean=10.5
    token_level_rewards = torch.tensor(
        [
            [1.0, 2.0, 3.0],  # sum = 6.0, group 0
            [1.0, 1.0, 1.0],  # sum = 3.0, group 0
            [3.0, 3.0, 3.0],  # sum = 9.0, group 1
            [4.0, 4.0, 4.0],  # sum = 12.0, group 1
        ]
    )
    response_mask = torch.ones_like(token_level_rewards)
    index = np.array([0, 0, 1, 1])

    adv, ret = compute_maxrl_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
    )

    expected = (
        torch.tensor([1.5 / (4.5 + 1e-6), -1.5 / (4.5 + 1e-6), -1.5 / (10.5 + 1e-6), 1.5 / (10.5 + 1e-6)]).unsqueeze(-1)
        * response_mask
    )

    assert adv.shape == token_level_rewards.shape
    assert torch.allclose(adv, ret), "Advantages and returns should be equal with MAXRL"
    assert torch.allclose(adv, expected, atol=1e-5), f"Expected {expected}, got {adv}"


def test_compute_gae_advantage_return(advantage_test_data):
    rewards, values, response_mask, index = advantage_test_data

    adv, ret = compute_gae_advantage_return(
        token_level_rewards=rewards,
        values=values,
        response_mask=response_mask,
        gamma=1.0,
        lambd=1.0,  # no discounting for simplicity
    )

    expected_ret = torch.tensor([[6.0, 5.0, 3.0]])

    # The advantages will be whitened, so we just check the shape and that they're not all zeros
    assert adv.shape == rewards.shape
    assert not torch.allclose(adv, torch.zeros_like(adv))
    assert ret.shape == expected_ret.shape
    assert torch.allclose(ret, expected_ret, atol=1e-5)


def test_compute_gae_advantage_return_with_masking(advantage_test_data):
    rewards, values, _, _ = advantage_test_data
    response_mask = torch.tensor([[1.0, 0.0, 1.0]])  # Mask out the second token

    adv, ret = compute_gae_advantage_return(
        token_level_rewards=rewards,
        values=values,
        response_mask=response_mask,
        gamma=1.0,
        lambd=1.0,  # no discounting for simplicity
    )

    # The returns should be reversed cumulative rewards
    expected_ret = torch.tensor([[6.0, 5.0, 3.0]])
    expected_adv = torch.tensor([[0.7071, 0.1768, -0.7071]])

    assert torch.allclose(ret, expected_ret, atol=1e-5)
    assert torch.allclose(adv, expected_adv, atol=1e-4)


def test_compute_gae_advantage_return_gamma(advantage_test_data):
    rewards, values, response_mask, _ = advantage_test_data

    _, ret = compute_gae_advantage_return(
        token_level_rewards=rewards,
        values=values,
        response_mask=response_mask,
        gamma=0.5,
        lambd=1.0,
    )

    expected_ret = torch.tensor([[2.7500, 3.5000, 3.0000]])
    assert torch.allclose(ret, expected_ret, atol=1e-5)


def test_compute_gae_advantage_return_lam(advantage_test_data):
    rewards, values, response_mask, _ = advantage_test_data

    _, ret = compute_gae_advantage_return(
        token_level_rewards=rewards,
        values=values,
        response_mask=response_mask,
        lambd=0.5,
        gamma=1.0,
    )

    expected_ret = torch.tensor([[3.6250, 4.2500, 3.0000]])
    assert torch.allclose(ret, expected_ret, atol=1e-5)


def test_reduce_loss():
    """Test that reduce_loss computes the masked sum correctly."""
    loss = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])

    # With mask: sum of valid losses = 1.0 + 2.0 + 3.0 + 4.0 = 10.0
    result = reduce_loss(loss, loss_mask)
    assert torch.allclose(result, torch.tensor(10.0))

    # Without mask: sum of all losses = 1+2+3+4+5+6 = 21.0
    result_no_mask = reduce_loss(loss, None)
    assert torch.allclose(result_no_mask, torch.tensor(21.0))


def test_adaptive_kl_controller_update():
    controller = AdaptiveKLController(init_kl_coef=0.2, target=0.1, horizon=100)
    controller.update(current=0.2, n_steps=10)

    # Expected error: (0.2 / 0.1 - 1) = 1 → clipped to 0.2
    # Mult = 1 + 0.2 * 10 / 100 = 1.02
    expected = 0.2 * 1.02
    assert math.isclose(controller.value, expected, rel_tol=1e-5)


def test_fixed_kl_controller():
    controller = FixedKLController(kl_coef=0.1)
    controller.update(current=1.0, n_steps=10)
    assert controller.value == 0.1  # Should remain unchanged


def test_base_function_registry_registration_and_retrieval():
    """Test basic registration and retrieval functionality of BaseFunctionRegistry."""

    def dummy_function(**kwargs):
        return torch.zeros_like(kwargs["token_level_rewards"]), torch.zeros_like(kwargs["token_level_rewards"])

    # Register function
    AdvantageEstimatorRegistry.register("test_basic", dummy_function)

    # Test retrieval
    retrieved_func = AdvantageEstimatorRegistry.get("test_basic")
    assert retrieved_func == dummy_function

    # Test it's in available list
    assert "test_basic" in AdvantageEstimatorRegistry.list_available()

    # Clean up
    AdvantageEstimatorRegistry.unregister("test_basic")


def test_base_function_registry_error_handling():
    """Test error handling in BaseFunctionRegistry."""

    def dummy_function(**kwargs):
        return None, None

    # Test getting non-existent function
    with pytest.raises(ValueError, match="Unknown advantage estimator"):
        AdvantageEstimatorRegistry.get("non_existent")

    # Test unregistering non-existent function
    with pytest.raises(ValueError, match="not registered"):
        AdvantageEstimatorRegistry.unregister("non_existent")

    # Test duplicate registration
    AdvantageEstimatorRegistry.register("test_dup", dummy_function)
    with pytest.raises(ValueError, match="already registered"):
        AdvantageEstimatorRegistry.register("test_dup", dummy_function)

    # Clean up
    AdvantageEstimatorRegistry.unregister("test_dup")


def test_base_registry_unregister():
    """Test unregistration functionality."""

    def dummy_function(**kwargs):
        return torch.zeros_like(kwargs["token_level_rewards"]), torch.zeros_like(kwargs["token_level_rewards"])

    # Register and verify
    AdvantageEstimatorRegistry.register("test_unregister", dummy_function)
    assert "test_unregister" in AdvantageEstimatorRegistry.list_available()

    # Unregister and verify
    AdvantageEstimatorRegistry.unregister("test_unregister")
    assert "test_unregister" not in AdvantageEstimatorRegistry.list_available()


def test_advantage_estimator_registry_specific():
    """Test AdvantageEstimatorRegistry-specific functionality."""

    @register_advantage_estimator("test_decorator")
    def decorated_estimator(**kwargs):
        return torch.ones_like(kwargs["token_level_rewards"]), torch.ones_like(kwargs["token_level_rewards"])

    # Test decorator worked
    assert "test_decorator" in AdvantageEstimatorRegistry.list_available()
    retrieved = AdvantageEstimatorRegistry.get("test_decorator")
    assert retrieved == decorated_estimator

    # Test integration with compute_advantages_and_returns
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    response_mask = torch.tensor([[1.0, 1.0, 1.0]])
    index = np.array(["0", "0", "0"])

    adv, ret = compute_advantages_and_returns(
        token_level_rewards=rewards, response_mask=response_mask, index=index, adv_estimator="test_decorator", config={}
    )

    assert torch.allclose(adv, torch.ones_like(rewards))
    assert torch.allclose(ret, torch.ones_like(rewards))

    # Clean up
    AdvantageEstimatorRegistry.unregister("test_decorator")


def test_policy_loss_registry_specific():
    """Test PolicyLossRegistry-specific functionality."""
    from skyrl.train.config import AlgorithmConfig

    @register_policy_loss("test_policy_decorator")
    def decorated_policy_loss(log_probs, old_log_probs, advantages, config, loss_mask=None, rollout_log_probs=None):
        return torch.tensor(1.5), {"clip_ratio": 0.3}

    # Test decorator worked
    assert "test_policy_decorator" in PolicyLossRegistry.list_available()
    retrieved = PolicyLossRegistry.get("test_policy_decorator")
    assert retrieved == decorated_policy_loss

    # Test function execution
    config = AlgorithmConfig(policy_loss_type="test_policy_decorator")
    loss, loss_metrics = retrieved(
        log_probs=torch.tensor([[0.1]]),
        old_log_probs=torch.tensor([[0.2]]),
        advantages=torch.tensor([[1.0]]),
        config=config,
    )
    assert loss.item() == 1.5
    assert loss_metrics["clip_ratio"] == 0.3

    # Test error message includes "Policy loss"
    with pytest.raises(ValueError, match="Unknown policy loss"):
        PolicyLossRegistry.get("non_existent_policy")

    # Clean up
    PolicyLossRegistry.unregister("test_policy_decorator")


def test_registry_cross_ray_process():
    """Test that registry works with Ray and that functions can be retrieved and called from different processes"""
    try:
        import ray

        from skyrl.train.config import AlgorithmConfig

        if not ray.is_initialized():
            ray.init()

        # Create test functions
        def test_policy_loss(log_probs, old_log_probs, advantages, config, loss_mask=None):
            return torch.tensor(2.0), {"clip_ratio": 0.5}

        def test_policy_loss_2(log_probs, old_log_probs, advantages, config, loss_mask=None):
            return torch.tensor(3.0), {"clip_ratio": 0.6}

        def test_advantage_estimator(**kwargs):
            rewards = kwargs["token_level_rewards"]
            return rewards * 2, rewards * 3

        # Test basic registration and retrieval
        PolicyLossRegistry.register("cross_process_test", test_policy_loss)
        AdvantageEstimatorRegistry.register("cross_process_adv_test", test_advantage_estimator)

        # Test Ray integration
        @ray.remote
        def test_ray_registry_access():
            policy_loss = PolicyLossRegistry.get("cross_process_test")
            adv_estimator = AdvantageEstimatorRegistry.get("cross_process_adv_test")

            loss, loss_metrics = policy_loss(
                log_probs=torch.tensor([[0.1]]),
                old_log_probs=torch.tensor([[0.2]]),
                advantages=torch.tensor([[1.0]]),
                config=AlgorithmConfig(policy_loss_type="cross_process_test"),
            )

            adv, ret = adv_estimator(
                token_level_rewards=torch.tensor([[1.0, 2.0]]),
                response_mask=torch.tensor([[1.0, 1.0]]),
                index=np.array(["0", "0"]),
            )
            return loss, loss_metrics, adv, ret

        # Run Ray task
        loss, loss_metrics, adv, ret = ray.get(test_ray_registry_access.remote())
        assert loss.item() == 2.0
        assert loss_metrics["clip_ratio"] == 0.5
        assert adv.shape == torch.Size([1, 2])
        assert ret.shape == torch.Size([1, 2])

        # test that registration works after ray init as well
        PolicyLossRegistry.register("cross_process_test_2", test_policy_loss_2)
        loss_2, loss_metrics_2 = PolicyLossRegistry.get("cross_process_test_2")(
            log_probs=torch.tensor([[0.1]]),
            old_log_probs=torch.tensor([[0.2]]),
            advantages=torch.tensor([[1.0]]),
            config=AlgorithmConfig(policy_loss_type="cross_process_test_2"),
        )
        assert loss_2.item() == 3.0
        assert loss_metrics_2["clip_ratio"] == 0.6
    finally:
        PolicyLossRegistry.reset()
        AdvantageEstimatorRegistry.reset()


def test_registry_named_actor_creation():
    """Test that the registry creates named Ray actors and properly serializes functions."""
    try:
        import ray

        if not ray.is_initialized():
            ray.init()

        def test_func(**kwargs):
            rewards = kwargs["token_level_rewards"]
            return rewards * 2, rewards * 3

        # Register function (should create/use named actor)
        AdvantageEstimatorRegistry.register("named_actor_test", test_func)

        # Verify local retrieval works
        retrieved = AdvantageEstimatorRegistry.get("named_actor_test")
        assert retrieved == test_func

        # Verify named actor exists and contains function
        actor = ray.get_actor("advantage_estimator_registry")
        assert actor is not None

        available_in_actor = ray.get(actor.list_available.remote())
        assert "named_actor_test" in available_in_actor

        # Verify function serialization/deserialization
        serialized_func = ray.get(actor.get.remote("named_actor_test"))
        assert serialized_func is not None

        import cloudpickle

        deserialized_func = cloudpickle.loads(serialized_func)

        # Test deserialized function works
        test_rewards = torch.tensor([[1.0, 2.0]])
        result = deserialized_func(
            token_level_rewards=test_rewards,
            response_mask=torch.tensor([[1.0, 1.0]]),
            index=np.array(["0", "0"]),
        )

        assert torch.allclose(result[0], test_rewards * 2)
        assert torch.allclose(result[1], test_rewards * 3)

    finally:
        AdvantageEstimatorRegistry.reset()


def test_registry_reset_after_ray_shutdown():
    """
    Test that the registry resets properly after ray is shutdown.

    This mimics when we run multiple unit tests in a row with ray inits and shutdowns.
    """

    def _register_func_and_verify():
        """Register a function and verify it works."""

        def test_func(**kwargs):
            rewards = kwargs["token_level_rewards"]
            return rewards * 2, rewards * 3

        AdvantageEstimatorRegistry.register("named_actor_test", test_func)
        retrieved = AdvantageEstimatorRegistry.get("named_actor_test")
        assert retrieved == test_func
        actor = ray.get_actor("advantage_estimator_registry")
        assert actor is not None

    try:
        import ray

        # 1. Initialize ray and register function
        if not ray.is_initialized():
            ray.init()
        _register_func_and_verify()

        # 2. Shutdown ray
        ray.shutdown()

        # 3. Initialize ray, reset registry, and register function
        ray.init()
        AdvantageEstimatorRegistry.reset()
        _register_func_and_verify()

    finally:
        ray.shutdown()


class TestApplyLossReductionToAdvantagesMinibatch:
    """Tests for apply_loss_reduction_to_advantages_minibatch."""

    def test_token_mean(self):
        advantages = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        # valid tokens: 1+2+4+5+6 = 18, count = 5, mean = 3.6
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="token_mean",
            micro_batch_size=1,
            max_seq_len=3,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(3.6))

    def test_token_mean_all_masked(self):
        """Token mean with all-zero mask should produce zero loss, not NaN."""
        advantages = torch.tensor([[1.0, 2.0]])
        loss_mask = torch.tensor([[0.0, 0.0]])
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="token_mean",
            micro_batch_size=1,
            max_seq_len=2,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(0.0))

    def test_sequence_mean(self):
        advantages = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        # seq 0: token mean = (1+2)/2 = 1.5
        # seq 1: token mean = 3/1 = 3.0
        # sequence mean = (1.5 + 3.0) / 2 = 2.25
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="sequence_mean",
            micro_batch_size=1,
            max_seq_len=2,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(2.25))

    def test_seq_mean_token_sum_norm(self):
        advantages = torch.tensor([[2.0, 3.0], [9.0, 12.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        # seq 0: (2+3)/10 = 0.5
        # seq 1: 9/10 = 0.9
        # mean across batch = (0.5 + 0.9) / 2 = 0.7
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="seq_mean_token_sum_norm",
            micro_batch_size=1,
            max_seq_len=10,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(0.7))

    def test_token_mean_legacy(self):
        """Legacy token mean: per-microbatch token mean, then averaged across microbatches."""
        # 4 sequences, micro_batch_size=2 -> 2 microbatches
        advantages = torch.tensor([[2.0, 4.0], [6.0, 8.0], [10.0, 12.0], [14.0, 16.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
        # microbatch 0: token mean = (2+4+6)/3 = 4
        # microbatch 1: token mean = (10+12+14+16)/4 = 13
        # average of microbatch means = (4.0 + 13.0) / 2 = 8.5
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="token_mean_legacy",
            micro_batch_size=2,
            max_seq_len=2,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(8.5))

    def test_prompt_mean(self):
        """Prompt mean: token mean within each prompt group, then average over prompts."""
        # 4 sequences forming 2 prompts (2 samples each): rows [0,1] -> p0, rows [2,3] -> p1.
        advantages = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
        prompt_boundaries = [(0, 2), (2, 4)]
        # prompt 0: token mean = (1+2+3)/3 = 2.0
        # prompt 1: token mean = (5+6+7+8)/4 = 6.5
        # mean over prompts = (2.0 + 6.5) / 2 = 4.25
        scaled = apply_loss_reduction_to_advantages_minibatch(
            advantages=advantages,
            loss_mask=loss_mask,
            loss_reduction="prompt_mean",
            micro_batch_size=1,
            max_seq_len=2,
            prompt_boundaries=prompt_boundaries,
        )
        loss = reduce_loss(scaled, loss_mask)
        assert torch.allclose(loss, torch.tensor(4.25))

    @pytest.mark.parametrize(
        "loss_reduction", ["token_mean", "sequence_mean", "seq_mean_token_sum_norm", "prompt_mean"]
    )
    def test_rows_and_prompts_that_train_nothing_do_not_dilute_the_loss(self, loss_reduction):
        """A masked or filtered trajectory, or a whole filtered prompt, is not counted in any mean."""
        advantages = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 9.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
        kwargs = dict(loss_reduction=loss_reduction, micro_batch_size=1, max_seq_len=2)
        # Prompts: rows 0-2 (row 2 masked), row 3, and row 4 (filtered whole).
        with_untrained = reduce_loss(
            apply_loss_reduction_to_advantages_minibatch(
                advantages, loss_mask, prompt_boundaries=[(0, 3), (3, 4), (4, 5)], **kwargs
            ),
            loss_mask,
        )
        trained = [0, 1, 3]
        without = reduce_loss(
            apply_loss_reduction_to_advantages_minibatch(
                advantages[trained], loss_mask[trained], prompt_boundaries=[(0, 2), (2, 3)], **kwargs
            ),
            loss_mask[trained],
        )
        torch.testing.assert_close(with_untrained, without)

    @pytest.mark.parametrize("loss_reduction", ["token_mean", "sequence_mean", "seq_mean_token_sum_norm"])
    def test_chunks_with_the_step_normalization_sum_to_the_whole(self, loss_reduction):
        """Chunks of a mini-batch scaled with its normalization give the whole mini-batch's loss."""
        advantages = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        loss_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
        whole = TrainingInputBatch(
            {"sequences": torch.zeros(4, 3), "loss_mask": loss_mask, "attention_mask": torch.ones(4, 3)}
        )
        kwargs = dict(loss_reduction=loss_reduction, micro_batch_size=1, max_seq_len=2)
        expected = reduce_loss(
            apply_loss_reduction_to_advantages_minibatch(advantages, loss_mask, **kwargs),
            loss_mask,
        )
        normalization = MinibatchLossNormalization.from_batch(whole)
        actual = sum(
            reduce_loss(
                apply_loss_reduction_to_advantages_minibatch(
                    advantages[start:end],
                    loss_mask[start:end],
                    normalization=normalization,
                    **kwargs,
                ),
                loss_mask[start:end],
            )
            for start, end in [(0, 2), (2, 4)]
        )
        torch.testing.assert_close(actual, expected)

    def test_prompt_mean_requires_boundaries(self):
        """prompt_mean without prompt_boundaries should raise ValueError."""
        advantages = torch.tensor([[1.0, 2.0]])
        loss_mask = torch.tensor([[1.0, 1.0]])
        with pytest.raises(ValueError, match="prompt_mean"):
            apply_loss_reduction_to_advantages_minibatch(
                advantages=advantages,
                loss_mask=loss_mask,
                loss_reduction="prompt_mean",
                micro_batch_size=1,
                max_seq_len=2,
            )

    def test_invalid_loss_reduction_raises(self):
        """Invalid loss_reduction should raise ValueError."""
        advantages = torch.tensor([[1.0]])
        loss_mask = torch.tensor([[1.0]])
        with pytest.raises(ValueError, match="Invalid loss reduction type"):
            apply_loss_reduction_to_advantages_minibatch(
                advantages=advantages,
                loss_mask=loss_mask,
                loss_reduction="invalid",
                micro_batch_size=1,
                max_seq_len=1,
            )
