import skyrl_gym
import pytest
from omegaconf import DictConfig

from skyrl_gym.envs.gsm8k.utils import compute_score_components


@pytest.mark.parametrize(
    "output, ground_truth, expected",
    [
        ("The answer is #### 42", "42", 1.0),
        ("The answer is #### 42", "43", 0.0),
        # answer is not in the expected format
        ("The answer is 42", "42", 0.0),
    ],
)
def test_compute_score(output, ground_truth, expected):
    env = skyrl_gym.make(
        "gsm8k",
        env_config=DictConfig({"env_class": "gsm8k"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": ground_truth}},
    )
    # Skip init() since it's not used in this test
    step_output = env.step(output)
    assert step_output["reward"] == expected


@pytest.mark.parametrize(
    "output, ground_truth, expected",
    [
        ("The answer is #### 42", "42", {"correct": 1.0, "format": 1.0, "length": 1.0}),
        ("The answer is #### 42", "43", {"correct": 0.0, "format": 1.0, "length": 1.0}),
        ("The answer is 42", "42", {"correct": 0.0, "format": 0.0, "length": 1.0}),
    ],
)
def test_compute_score_components(output, ground_truth, expected):
    assert compute_score_components(output, ground_truth) == expected


def test_compute_score_components_length_budget():
    long_output = "x" * 2000 + " #### 42"
    components = compute_score_components(long_output, "42", max_response_chars=1024)
    assert components == {"correct": 1.0, "format": 1.0, "length": 0.0}


def test_gsm8k_multi_reward_env():
    env = skyrl_gym.make(
        "gsm8k_multi_reward",
        env_config=DictConfig({"env_class": "gsm8k_multi_reward"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": "42"}},
    )
    step_output = env.step("The answer is #### 42")
    assert step_output["done"] is True
    assert step_output["reward_components"] == {"correct": 1.0, "format": 1.0, "length": 1.0}
    # The scalar reward stays the sum of the channels, so GRPO-style estimators are unaffected.
    assert step_output["reward"] == sum(step_output["reward_components"].values())

    step_output = env.step("no formatted answer")
    assert step_output["reward_components"]["correct"] == 0.0
    assert step_output["reward_components"]["format"] == 0.0
    assert step_output["reward"] == 1.0  # only the length channel fires


def test_gsm8k_multi_reward_env_max_response_chars():
    env = skyrl_gym.make(
        "gsm8k_multi_reward",
        env_config=DictConfig({"env_class": "gsm8k_multi_reward"}),
        extras={"reward_spec": {"ground_truth": "42"}, "max_response_chars": 10},
    )
    step_output = env.step("The answer is #### 42")
    assert step_output["reward_components"]["length"] == 0.0


def test_gsm8k_multi_reward_env_correctness_metric():
    """A wrong but formatted, short answer has positive summed reward yet must not count as correct."""
    env = skyrl_gym.make(
        "gsm8k_multi_reward",
        env_config=DictConfig({"env_class": "gsm8k_multi_reward"}),
        extras={"reward_spec": {"ground_truth": "42"}},
    )
    wrong = env.step("The answer is #### 43")
    assert wrong["reward"] == 2.0  # format + length fire, so reward-based pass@N would count this
    assert wrong["reward_components"]["correct"] == 0.0
    assert env.get_metrics() == {"correct": 0.0}

    right = env.step("The answer is #### 42")
    assert right["reward_components"]["correct"] == 1.0
    assert env.get_metrics() == {"correct": 1.0}

    # The default aggregator averages the per-episode correctness into environment/correct.
    assert type(env).aggregate_metrics([{"correct": 0.0}, {"correct": 1.0}]) == {"correct": 0.5}


def test_step_output_reward_components_is_optional():
    """reward_components must be an optional key without typing.NotRequired (Python 3.10 support)."""
    from skyrl_gym.envs.base_text_env import BaseTextEnvStepOutput

    assert "reward_components" in BaseTextEnvStepOutput.__optional_keys__
    assert "reward_components" not in BaseTextEnvStepOutput.__required_keys__
    output = BaseTextEnvStepOutput(observations=[], reward=1.0, done=True, metadata={})
    assert "reward_components" not in output
