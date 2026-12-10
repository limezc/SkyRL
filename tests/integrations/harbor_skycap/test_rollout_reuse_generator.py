"""HarborSkycapGenerator journaling and rollout reuse end-to-end on CPU.

A fake trial talks HTTP to a real skycap CaptureService in token mode, which writes
skycap records to disk and serves a real RolloutJournal; a second generator restores
complete and partial groups (including R3 routed experts) directly from those records.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("skycap")
pytest.importorskip("harbor")

import pytest_asyncio  # noqa: E402
from aiohttp.test_utils import TestServer  # noqa: E402

from skycap import CaptureService  # noqa: E402
from skyrl.integration.harbor_skycap import harbor_generator  # noqa: E402
from skyrl.integration.harbor_skycap.compose import TrialOutcome  # noqa: E402
from skyrl.integration.harbor_skycap.engine import SkyRLEngine  # noqa: E402
from skyrl.integration.harbor_skycap.harbor_generator import (
    HarborSkycapGenerator,  # noqa: E402
)
from skyrl.train.generators.base import TrajectoryID  # noqa: E402
from skyrl.train.generators.rollout_journal import (  # noqa: E402
    JournaledTrajectory,
    RolloutJournal,
    replay_journal,
    reuses_rollouts,
    row_hash,
)
from tests.integrations.harbor_skycap.fakes import (  # noqa: E402
    TOP_K,
    FakeRenderer,
    FakeTrial,
    MockRouter,
)
from tests.integrations.harbor_skycap.test_harbor_skycap import (  # noqa: E402
    batch,
    generator_cfg,
    harbor_cfg,
)

pytestmark = pytest.mark.integrations

REPETITIONS = 3
R3 = SimpleNamespace(served_model_name="policy", enable_return_routed_experts=True)


def _bytes(value):
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, list):
        return [_bytes(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_bytes(item) for item in value)
    if hasattr(value, "token_ids") and hasattr(value, "offsets"):
        return (_bytes(value.token_ids), _bytes(value.offsets), value.top_k, _bytes(value.logprobs))
    return value


@pytest_asyncio.fixture
async def router():
    mock = MockRouter()
    server = TestServer(mock.app())
    await server.start_server()
    mock.url = str(server.make_url("")).rstrip("/")
    yield mock
    await server.close()


@pytest.fixture
def skycap(router, tmp_path):
    service = CaptureService(
        router.url,
        mode="tokens",
        renderer=FakeRenderer(),
        engine=SkyRLEngine(),
        model="policy",
        sampling_overrides={"top_k": TOP_K},
        sampling_mask=True,
        record_dir=str(tmp_path / "record"),
        host="127.0.0.1",
    )
    service.start()
    yield service
    service.stop()


@pytest.fixture
def fresh_skycap(router, tmp_path):
    """A freshly started skycap server sharing the same record directory (simulates a resume)."""
    service = CaptureService(
        router.url,
        mode="tokens",
        renderer=FakeRenderer(),
        engine=SkyRLEngine(),
        model="policy",
        sampling_overrides={"top_k": TOP_K},
        sampling_mask=True,
        record_dir=str(tmp_path / "record"),
        host="127.0.0.1",
    )
    service.start()
    yield service
    service.stop()


@pytest.fixture
def trials(monkeypatch, tmp_path):
    FakeTrial.configs = []
    FakeTrial.trials_root = tmp_path
    monkeypatch.setattr(harbor_generator, "Trial", FakeTrial)
    return FakeTrial


@pytest_asyncio.fixture
async def make(skycap, tmp_path):
    made = []

    def _make(
        service=skycap,
        *,
        record_dir=...,
        include_images: bool = False,
        **cfg,
    ) -> HarborSkycapGenerator:
        resolved_dir = str(tmp_path / "record") if record_dir is ... else record_dir
        gen = HarborSkycapGenerator(
            generator_cfg(**cfg),
            harbor_cfg(),
            [service.url],
            SimpleNamespace(weight_version=7),
            include_images=include_images,
            record_dir=resolved_dir,
        )
        made.append(gen)
        return gen

    yield _make
    for gen in made:
        await gen.close()


def test_trial_outcome_journal_round_trip_is_plain_json_without_samples() -> None:
    outcome = TrialOutcome(
        trajectory_id=TrajectoryID(instance_id="task-1", repetition_id=2),
        samples=["not-serialized"],
        reward=1.0,
        stop_reason="complete",
        e2e_time=12.5,
        unbridged_calls=1,
        missing_routes=False,
        capture_id="tr_abc",
        record="/tmp/skycap/tr_abc.json.zst",
    )
    encoded = outcome.to_journal()
    assert "samples" not in encoded
    restored = TrialOutcome.from_journal(json.loads(json.dumps(encoded)))
    assert restored == TrialOutcome(
        trajectory_id=TrajectoryID(instance_id="task-1", repetition_id=2),
        samples=[],
        reward=1.0,
        stop_reason="complete",
        e2e_time=12.5,
        unbridged_calls=1,
        missing_routes=False,
        capture_id="tr_abc",
        record="/tmp/skycap/tr_abc.json.zst",
    )


def test_supports_rollout_reuse_requires_record_dir_and_no_images(make) -> None:
    assert reuses_rollouts(make())
    assert not reuses_rollouts(make(record_dir=None))
    assert not reuses_rollouts(make(include_images=True))


@pytest.mark.asyncio
async def test_complete_group_restores_from_records_without_running_trials(
    make, trials, tmp_path, fresh_skycap
) -> None:
    journal_dir = str(tmp_path / "journal")
    journal = RolloutJournal(journal_dir, writer="run1")
    recorder = journal.recorder(
        "linear", epoch=0, scheduled_step=3, num_trajectories=REPETITIONS, row_hash_value=row_hash({"uid": "linear"})
    )
    original = await make().generate(
        batch("linear", repetitions=REPETITIONS), disable_tqdm=True, rollout_recorder=recorder
    )
    journal.close()

    journaled = replay_journal(journal_dir, epoch=0)["linear"]
    assert journaled.is_complete
    assert all(t.capture_id is not None and t.record is not None for t in journaled.trajectories.values())

    trials.configs.clear()
    restored = await make(fresh_skycap).generate(
        batch("linear", repetitions=REPETITIONS),
        disable_tqdm=True,
        restored_trajectories=list(journaled.trajectories.values()),
    )

    assert trials.configs == []
    for key in ("prompt_token_ids", "response_ids", "rewards", "loss_masks", "rollout_logprobs", "is_last_step"):
        assert _bytes(restored[key]) == _bytes(original[key]), key


@pytest.mark.asyncio
async def test_partial_group_relaunches_only_missing_trials_and_journals_them(
    make, trials, tmp_path, fresh_skycap
) -> None:
    journal_dir = str(tmp_path / "journal")
    journal = RolloutJournal(journal_dir, writer="run1")
    recorder = journal.recorder(
        "linear", epoch=0, scheduled_step=3, num_trajectories=REPETITIONS, row_hash_value=row_hash({"uid": "linear"})
    )
    original = await make().generate(
        batch("linear", repetitions=REPETITIONS), disable_tqdm=True, rollout_recorder=recorder
    )
    journal.close()
    journaled = replay_journal(journal_dir, epoch=0)["linear"]
    kept = [journaled.trajectories[0], journaled.trajectories[2]]

    trials.configs.clear()
    journal2 = RolloutJournal(journal_dir, writer="run2")
    resumed_recorder = journal2.resume_group(journaled, scheduled_step=5)
    partial = await make(fresh_skycap).generate(
        batch("linear", repetitions=REPETITIONS),
        disable_tqdm=True,
        rollout_recorder=resumed_recorder,
        restored_trajectories=kept,
    )
    journal2.close()

    assert len(trials.configs) == 1
    assert [tid.repetition_id for tid in partial["trajectory_ids"]] == [0, 1, 2]
    for key in ("prompt_token_ids", "response_ids", "rewards", "loss_masks", "rollout_logprobs"):
        assert _bytes(partial[key][0]) == _bytes(original[key][0]), key
        assert _bytes(partial[key][2]) == _bytes(original[key][2]), key


@pytest.mark.asyncio
async def test_a_restored_group_of_timed_out_trials_passes_the_first_batch_check(make, trials) -> None:
    # Timed-out trials are masked, so they are journaled without a record and restore without samples.
    restored = [
        JournaledTrajectory(
            repetition_id=rep,
            scheduled_step=3,
            completed_step=3,
            capture_id=None,
            record=None,
            outcome=TrialOutcome(
                trajectory_id=TrajectoryID(instance_id="linear", repetition_id=rep), stop_reason="agent_timeout"
            ).to_journal(),
        )
        for rep in range(REPETITIONS)
    ]

    output = await make().generate(
        batch("linear", repetitions=REPETITIONS), disable_tqdm=True, restored_trajectories=restored
    )

    assert trials.configs == []
    assert output["stop_reasons"] == ["error"] * REPETITIONS
    assert output["loss_masks"] == [[0]] * REPETITIONS


@pytest.mark.asyncio
async def test_r3_complete_and_partial_groups_restore_on_fresh_server(make, trials, tmp_path, fresh_skycap) -> None:
    journal_dir = str(tmp_path / "journal_r3")
    journal = RolloutJournal(journal_dir, writer="run1")
    recorder = journal.recorder(
        "linear", epoch=0, scheduled_step=3, num_trajectories=REPETITIONS, row_hash_value=row_hash({"uid": "linear"})
    )
    original = await make(inference_engine=R3).generate(
        batch("linear", repetitions=REPETITIONS), disable_tqdm=True, rollout_recorder=recorder
    )
    journal.close()
    journaled = replay_journal(journal_dir, epoch=0)["linear"]
    assert journaled.is_complete

    # Complete restore on a freshly started server runs no trials and reproduces exact routes.
    trials.configs.clear()
    restored = await make(fresh_skycap, inference_engine=R3).generate(
        batch("linear", repetitions=REPETITIONS),
        disable_tqdm=True,
        restored_trajectories=list(journaled.trajectories.values()),
    )
    assert trials.configs == []
    for key in (
        "prompt_token_ids",
        "response_ids",
        "rewards",
        "loss_masks",
        "rollout_logprobs",
        "rollout_expert_indices",
    ):
        assert _bytes(restored[key]) == _bytes(original[key]), key

    # Partial restore runs only rep 1 and keeps exact routes for reps 0 and 2.
    kept = [journaled.trajectories[0], journaled.trajectories[2]]
    partial = await make(fresh_skycap, inference_engine=R3).generate(
        batch("linear", repetitions=REPETITIONS), disable_tqdm=True, restored_trajectories=kept
    )
    assert len(trials.configs) == 1
    assert _bytes(partial["rollout_expert_indices"][0]) == _bytes(original["rollout_expert_indices"][0])
    assert _bytes(partial["rollout_expert_indices"][2]) == _bytes(original["rollout_expert_indices"][2])
