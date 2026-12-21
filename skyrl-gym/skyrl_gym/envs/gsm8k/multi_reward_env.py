from typing import Any, Dict, Optional

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
from skyrl_gym.envs.gsm8k import utils


class GSM8kMultiRewardEnv(BaseTextEnv):
    """
    Single-turn GSM8K environment exposing per-channel rewards (correct / format / length)
    for estimators that normalize each reward channel separately, e.g. GDPO.
    """

    def __init__(self, env_config: Any = None, extras: Optional[Dict[str, Any]] = None):
        super().__init__()
        extras = extras or {}
        assert "reward_spec" in extras, "reward_spec field is required"
        assert "ground_truth" in extras["reward_spec"], "ground_truth is required in reward_spec field"
        self.ground_truth = extras["reward_spec"]["ground_truth"]
        self.max_response_chars = int(extras.get("max_response_chars", 1024))
        self._last_correct = 0.0

    def step(self, action: str) -> BaseTextEnvStepOutput:
        components = utils.compute_score_components(
            action, self.ground_truth, max_response_chars=self.max_response_chars
        )
        self._last_correct = components["correct"]
        return BaseTextEnvStepOutput(
            observations=[],
            reward=sum(components.values()),
            reward_components=components,
            done=True,
            metadata={},
        )

    def get_metrics(self) -> Dict[str, Any]:
        # The scalar reward is the channel sum, so reward-based pass@N counts any positive
        # channel (e.g. format+length on a wrong answer). Report correctness separately.
        return {"correct": self._last_correct}
