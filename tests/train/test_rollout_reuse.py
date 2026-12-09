"""Reusing finished rollouts on resume: the journal, sorting its groups, the checkpoint pointer, and the
generation worker's restored groups. CPU only; nothing here starts Ray."""

import asyncio
import json
import os
from collections import deque
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from skyrl.train.fully_async_trainer import (
    RESTORE_FAILED_METRIC,
    FullyAsyncRayPPOTrainer,
    _AsyncDataloader,
    _RestoredGroup,
)
from skyrl.train.generators.rollout_journal import (
    JournaledGroup,
    JournaledTrajectory,
    RolloutJournal,
    plan_restore,
    replay_journal,
    reuses_rollouts,
    row_hash,
)
from tests.train.test_fully_async_trainer import _make_async_dataloader

N = 4


def _row(uid: str) -> dict:
    return {"prompt": [{"role": "user", "content": f"task {uid}"}], "env_class": None, "env_extras": {}, "uid": uid}


class _Dataset(list):
    """A train dataset of rows; collating one item gives the row, as a fully async draw does."""

    @staticmethod
    def collate_fn(items):
        return items


def _journal_group(journal: RolloutJournal, uid: str, finished: List[int], *, epoch=0, step=1, record_dir="/r"):
    recorder = journal.recorder(
        uid, epoch=epoch, scheduled_step=step, num_trajectories=N, row_hash_value=row_hash(_row(uid))
    )
    for rep in finished:
        recorder.trajectory_finished(
            rep, {"uid": uid, "rep": rep}, capture_id=f"tr_{uid}_{rep}", record=f"{record_dir}/tr_{uid}_{rep}.json.zst"
        )


def _parts(journal_dir) -> List[str]:
    return sorted(name for name in os.listdir(journal_dir) if name.startswith("part-"))


# --------------------------------------------------------------------------------------
# Journal: write and replay
# --------------------------------------------------------------------------------------


def test_the_journal_replays_each_group_with_its_finished_trajectories(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u1", [0, 1, 2, 3], step=5)
    _journal_group(journal, "u2", [2])
    journal.close()

    groups = replay_journal(str(tmp_path), epoch=0)

    assert set(groups) == {"u1", "u2"}
    u1 = groups["u1"]
    assert u1.is_complete and u1.scheduled_step == 5 and u1.row_hash == row_hash(_row("u1"))
    assert u1.trajectories[3].outcome == {"uid": "u1", "rep": 3}
    assert u1.trajectories[3].capture_id == "tr_u1_3" and u1.trajectories[3].record == "/r/tr_u1_3.json.zst"
    assert not groups["u2"].is_complete and set(groups["u2"].trajectories) == {2}


def test_each_line_is_plain_json_on_disk_once_flushed(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u1", [0, 1])
    journal.flush()

    with open(journal.path) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2
    assert [line["rep"] for line in lines] == [0, 1]
    assert lines[0]["outcome"] == {"uid": "u1", "rep": 0}
    assert lines[0]["row_hash"] == row_hash(_row("u1"))
    journal.close()


def test_a_truncated_last_line_is_skipped(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u1", [0, 1])
    journal.close()
    with open(journal.path) as f:
        lines = f.readlines()
    # A crash cut the last write short.
    with open(journal.path, "w") as f:
        f.writelines(lines[:-1])
        f.write(lines[-1][: len(lines[-1]) // 2])

    groups = replay_journal(str(tmp_path), epoch=0)

    assert set(groups["u1"].trajectories) == {0}


def test_an_unreadable_line_mid_part_is_skipped(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u1", [0, 1])
    journal.close()
    with open(journal.path) as f:
        lines = f.readlines()
    with open(journal.path, "w") as f:
        f.writelines([lines[0], "{not json\n", *lines[1:]])

    assert set(replay_journal(str(tmp_path), epoch=0)["u1"].trajectories) == {0, 1}


def test_the_parts_of_every_writer_are_replayed_and_other_epochs_left_out(tmp_path):
    first = RolloutJournal(str(tmp_path), writer="a")
    second = RolloutJournal(str(tmp_path), writer="b")
    _journal_group(first, "u1", [0])
    _journal_group(second, "u2", [1])
    # Uids repeat across epochs.
    _journal_group(second, "u1", [0, 1, 2, 3], epoch=1)
    first.close()
    second.close()

    assert len(_parts(tmp_path)) == 2
    epoch_0 = replay_journal(str(tmp_path), epoch=0)
    assert set(epoch_0) == {"u1", "u2"} and set(epoch_0["u1"].trajectories) == {0}
    assert replay_journal(str(tmp_path), epoch=1)["u1"].is_complete


def test_replay_skips_the_given_uids(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u1", [0])
    _journal_group(journal, "u2", [0])
    journal.close()

    assert set(replay_journal(str(tmp_path), epoch=0, skip_uids={"u1"})) == {"u2"}


def test_a_resumed_group_is_journaled_again_so_the_new_journal_alone_holds_it(tmp_path):
    old = RolloutJournal(str(tmp_path / "old"), writer="a")
    _journal_group(old, "u1", [0, 2], step=3)
    old.close()
    group = replay_journal(str(tmp_path / "old"), epoch=0)["u1"]

    new = RolloutJournal(str(tmp_path / "new"), writer="b")
    recorder = new.resume_group(group, scheduled_step=9)
    recorder.trajectory_finished(1, "relaunched", capture_id="tr_new", record="/r/tr_new.json.zst")
    new.close()

    resumed = replay_journal(str(tmp_path / "new"), epoch=0)["u1"]
    assert resumed.row_hash == row_hash(_row("u1")) and resumed.num_trajectories == N
    assert {rep: t.scheduled_step for rep, t in resumed.trajectories.items()} == {0: 3, 2: 3, 1: 9}
    assert resumed.trajectories[2].outcome == {"uid": "u1", "rep": 2}
    assert resumed.scheduled_step == 3


def test_a_regenerated_group_does_not_keep_the_failed_restore_s_trajectories(tmp_path):
    # A restore journals the group again, fails, and regenerates it; a second crash leaves only rep 0 of the
    # regeneration finished. Replay must not fill the other reps in from the first generation.
    journal = RolloutJournal(str(tmp_path), writer="a")
    _journal_group(journal, "u", list(range(N)), step=1)
    recorder = journal.recorder("u", epoch=0, scheduled_step=5, num_trajectories=N, row_hash_value=row_hash(_row("u")))
    recorder.trajectory_finished(0, "regen", capture_id="tr_new", record="/r/tr_new.json.zst")
    journal.close()

    group = replay_journal(str(tmp_path), epoch=0)["u"]
    assert list(group.trajectories) == [0] and not group.is_complete
    assert group.trajectories[0].outcome == "regen" and group.scheduled_step == 5


def test_parts_are_named_by_start_time_so_replay_reads_them_oldest_first(tmp_path):
    first = RolloutJournal(str(tmp_path))
    second = RolloutJournal(str(tmp_path))
    _journal_group(first, "u", [0, 1], step=1)
    first.close()
    _journal_group(second, "u", [2], step=9)
    second.close()
    assert _parts(tmp_path) == sorted([os.path.basename(first.path), os.path.basename(second.path)])
    assert os.path.basename(first.path) < os.path.basename(second.path)
    # The later generation (on the other "host") wins.
    group = replay_journal(str(tmp_path), epoch=0)["u"]
    assert list(group.trajectories) == [2] and group.scheduled_step == 9


def test_a_trajectory_finished_twice_keeps_its_last_outcome(tmp_path):
    journal = RolloutJournal(str(tmp_path), writer="a")
    recorder = journal.recorder(
        "u1", epoch=0, scheduled_step=1, num_trajectories=N, row_hash_value=row_hash(_row("u1"))
    )
    recorder.trajectory_finished(0, "first", capture_id="tr_a", record="/r/tr_a.json.zst")
    recorder.trajectory_finished(0, "second", capture_id="tr_b", record="/r/tr_b.json.zst")
    journal.close()

    trajectory = replay_journal(str(tmp_path), epoch=0)["u1"].trajectories[0]
    assert (trajectory.outcome, trajectory.capture_id) == ("second", "tr_b")


# --------------------------------------------------------------------------------------
# plan_restore
# --------------------------------------------------------------------------------------


def _trajectory(rep: int, step: int, capture=True, done: Optional[int] = None) -> JournaledTrajectory:
    capture_id = f"tr_{rep}" if capture else None
    record = f"/r/tr_{rep}.json.zst" if capture else None
    return JournaledTrajectory(rep, step, step if done is None else done, capture_id, record, outcome={})


def _group(uid: str, reps, step: int = 8, n: int = N, capture=True, done: Optional[int] = None) -> JournaledGroup:
    return JournaledGroup(
        uid, 0, n, row_hash(_row(uid)), "gen", {rep: _trajectory(rep, step, capture, done) for rep in reps}
    )


def test_groups_are_sorted_into_complete_partial_consumed_and_stale():
    groups = {
        g.uid: g
        for g in [
            _group("trained", range(N)),
            _group("complete", range(N), step=7),
            _group("complete_older", range(N), step=5),
            _group("partial", [0, 3]),
            _group("stale", range(N), step=1),
        ]
    }

    plan = plan_restore(
        groups,
        consumed_uids={"trained"},
        resumed_step=9,
        max_staleness_steps=4,
        num_trajectories=N,
        record_exists=lambda path: True,
    )

    assert [g.uid for g in plan.complete] == ["complete_older", "complete"]
    assert [g.uid for g in plan.partial] == ["partial"]
    assert (plan.consumed, plan.stale) == (1, 1)
    assert plan.relaunched_trajectories == 2
    assert plan.restored_uids == {"complete", "complete_older", "partial"}
    assert plan.summary()["dropped_stale_groups"] == 1


def test_staleness_limit_bounds_every_token_on_both_sides_and_is_inclusive():
    # Past side: the oldest trajectory's scheduled step. Future side (generated after the checkpoint, e.g. in the
    # steps a crash lost): the newest trajectory's finish step, since its last tokens come from that policy.
    groups = {
        "past_edge": _group("past_edge", range(N), step=5),
        "past_far": _group("past_far", range(N), step=4, done=9),
        "future_edge": _group("future_edge", range(N), step=10, done=13),
        "future_far": _group("future_far", range(N), step=10, done=14),
    }
    # Scheduled in range, but one trajectory finished too far ahead.
    groups["mixed"] = _group("mixed", range(N), step=9, done=10)
    groups["mixed"].trajectories[0] = _trajectory(0, 9, done=14)

    plan = plan_restore(
        groups, consumed_uids=set(), resumed_step=9, max_staleness_steps=4, num_trajectories=N, record_exists=bool
    )

    assert {g.uid for g in plan.complete} == {"past_edge", "future_edge"}
    # Only the member that finished too far ahead is dropped: the rest of the group restores as partial.
    assert [(g.uid, sorted(g.trajectories)) for g in plan.partial] == [("mixed", [1, 2, 3])]
    assert (plan.stale, plan.stale_trajectories) == (2, 2 * N + 1)
    assert plan.relaunched_trajectories == 1


def test_a_complete_group_with_a_stale_member_restores_as_partial():
    group = _group("u", range(N), step=8)
    group.trajectories[2] = _trajectory(2, 3)  # scheduled long before the others, e.g. a slow straggler

    plan = plan_restore(
        {"u": group}, consumed_uids=set(), resumed_step=9, max_staleness_steps=4, num_trajectories=N, record_exists=bool
    )

    assert not plan.complete and [sorted(g.trajectories) for g in plan.partial] == [[0, 1, 3]]
    assert plan.summary()["dropped_stale_trajectories"] == 1 and plan.summary()["dropped_stale_groups"] == 0


def test_the_journal_records_the_step_each_trajectory_finished_at(tmp_path):
    step = [3]
    journal = RolloutJournal(str(tmp_path), writer="a", current_step=lambda: step[0])
    recorder = journal.recorder(
        "u", epoch=0, scheduled_step=3, num_trajectories=2, row_hash_value=row_hash({"uid": "u"})
    )
    recorder.trajectory_finished(0, "first", capture_id="tr_0", record="/r/tr_0")
    step[0] = 6
    recorder.trajectory_finished(1, "second", capture_id="tr_1", record="/r/tr_1")
    journal.close()

    group = replay_journal(str(tmp_path), epoch=0)["u"]
    assert [group.trajectories[r].completed_step for r in (0, 1)] == [3, 6]
    assert (group.scheduled_step, group.completed_step) == (3, 6)

    # A restored group journaled again keeps its trajectories' finish steps.
    again = RolloutJournal(str(tmp_path / "again"), writer="b", current_step=lambda: 9)
    again.resume_group(group, scheduled_step=9)
    again.close()
    assert replay_journal(str(tmp_path / "again"), epoch=0)["u"].completed_step == 6


def test_a_trajectory_whose_record_is_gone_is_relaunched():
    groups = {"u": _group("u", range(N))}
    missing = "/r/tr_1.json.zst"

    plan = plan_restore(
        groups,
        consumed_uids=set(),
        resumed_step=9,
        max_staleness_steps=4,
        num_trajectories=N,
        record_exists=lambda path: path != missing,
    )

    assert [g.uid for g in plan.partial] == ["u"] and set(plan.partial[0].trajectories) == {0, 2, 3}
    assert plan.unreadable_trajectories == 1


def test_a_masked_trajectory_needs_no_record():
    plan = plan_restore(
        {"u": _group("u", range(N), capture=False)},
        consumed_uids=set(),
        resumed_step=9,
        max_staleness_steps=4,
        num_trajectories=N,
        record_exists=lambda path: pytest.fail("checked a record of a trajectory that captured nothing"),
    )

    assert [g.uid for g in plan.complete] == ["u"]


def test_a_group_of_another_size_reuses_nothing():
    plan = plan_restore(
        {"u": _group("u", range(2), n=2)},
        consumed_uids=set(),
        resumed_step=9,
        max_staleness_steps=4,
        num_trajectories=N,
        record_exists=bool,
    )

    assert not plan.complete and not plan.partial
    assert plan.unreadable_trajectories == 2


# --------------------------------------------------------------------------------------
# The dataloader's reserved uids
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reserved_uids_are_not_drawn_until_the_epoch_ends():
    loader: _AsyncDataloader = _make_async_dataloader(num_prompts=4, mini_batch_size=2)
    loader.load_state_from_checkpoint({"0"}, set())
    loader.reserve_uids({"1", "3"})

    drawn = []
    while (batch := await loader.get_next_non_consumed_data()) is not None:
        drawn.append(batch[0]["uid"])
    assert drawn == ["2"]

    await loader.reset_at_epoch_end()
    drawn = []
    while (batch := await loader.get_next_non_consumed_data()) is not None:
        drawn.append(batch[0]["uid"])
    assert drawn == ["0", "1", "2", "3"]


# --------------------------------------------------------------------------------------
# The checkpoint's pointer
# --------------------------------------------------------------------------------------


def _trainer(tmp_path, *, journal: bool = True, discard: bool = False, n: int = N, max_staleness: int = 4):
    trainer = FullyAsyncRayPPOTrainer.__new__(FullyAsyncRayPPOTrainer)
    trainer.cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            discard_existing_rollouts_on_resume=discard,
            fully_async=SimpleNamespace(journal_rollouts=True, resumed_rollout_max_staleness_steps=None),
        ),
        generator=SimpleNamespace(n_samples_per_prompt=n),
    )
    trainer.async_train_dataloader = _make_async_dataloader(num_prompts=8, mini_batch_size=2)
    trainer.train_dataloader = SimpleNamespace(dataset=_Dataset([_row(str(i)) for i in range(8)]))
    trainer.epoch = 0
    trainer.global_step = 8
    trainer.max_staleness_steps = max_staleness
    trainer.all_metrics = {}
    trainer.all_timings = {}
    trainer.generator = _Generator()
    if journal:
        trainer._rollout_journal = RolloutJournal(str(tmp_path / "journal"), writer="now")
    return trainer


def test_the_state_points_at_the_journal_by_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = _trainer(tmp_path)
    trainer.async_train_dataloader.load_state_from_checkpoint({"0", "1", "2"}, {"2"})

    state = trainer._fully_async_state()

    assert sorted(state["consumed_uids"]) == ["0", "1", "2"] and state["filtered_uids"] == ["2"]
    assert state["epoch"] == 0
    assert state["rollouts"] == {"journal_dir": str(tmp_path / "journal")}
    # Reading it changes nothing.
    assert trainer._fully_async_state() == state
    trainer._rollout_journal.close()


def test_without_a_journal_the_state_has_no_pointer(tmp_path):
    trainer = _trainer(tmp_path, journal=False)

    assert set(trainer._fully_async_state()) == {"consumed_uids", "filtered_uids", "epoch"}


@pytest.mark.parametrize("journal", [True, False])
def test_the_pointer_round_trips_through_a_checkpoint(tmp_path, monkeypatch, journal):
    from skyrl.train.trainer import RayPPOTrainer

    saved = _trainer(tmp_path, journal=journal)
    saved.async_train_dataloader.load_state_from_checkpoint({"0", "1"}, set())
    checkpoint = tmp_path / "global_step_8"
    checkpoint.mkdir()
    torch.save(saved._fully_async_state(), checkpoint / "fully_async_state.pt")
    monkeypatch.setattr(RayPPOTrainer, "load_checkpoints", lambda self: (8, str(checkpoint)))

    loaded = FullyAsyncRayPPOTrainer.__new__(FullyAsyncRayPPOTrainer)
    step, _, consumed, filtered, epoch = loaded.load_checkpoints()

    assert (step, consumed, filtered, epoch) == (8, {"0", "1"}, set(), 0)
    expected = saved._fully_async_state().get("rollouts")
    assert loaded._resumed_rollouts == expected and (expected is not None) == journal
    if journal:
        saved._rollout_journal.close()


# --------------------------------------------------------------------------------------
# _restore_rollouts
# --------------------------------------------------------------------------------------


def _resumable(tmp_path, **kwargs):
    """A trainer resuming at step 9 from a journal holding a complete, a partial, a stale and a trained group."""
    old = RolloutJournal(str(tmp_path / "old_journal"), writer="old")
    records = tmp_path / "records"
    records.mkdir()
    _journal_group(old, "1", range(N), step=7, record_dir=str(records))
    _journal_group(old, "2", [1], step=8, record_dir=str(records))
    _journal_group(old, "3", range(N), step=2, record_dir=str(records))
    _journal_group(old, "0", range(N), step=6, record_dir=str(records))
    old.close()
    for uid, reps in [("1", range(N)), ("2", [1]), ("3", range(N)), ("0", range(N))]:
        for rep in reps:
            (records / f"tr_{uid}_{rep}.json.zst").touch()
    trainer = _trainer(tmp_path, **kwargs)
    trainer.async_train_dataloader.load_state_from_checkpoint({"0"}, set())
    trainer._resumed_rollouts = {"journal_dir": str(tmp_path / "old_journal")}
    return trainer


async def _drawn(loader) -> List[str]:
    drawn = []
    while (batch := await loader.get_next_non_consumed_data()) is not None:
        drawn.append(batch[0]["uid"])
    return drawn


@pytest.mark.asyncio
async def test_a_resume_queues_the_unconsumed_groups_and_reserves_their_uids(tmp_path):
    trainer = _resumable(tmp_path)

    trainer._restore_rollouts({"0"}, epoch=0)

    queued = list(trainer._rollouts_to_restore)
    assert [(r.group.uid, r.group.is_complete, r.row["uid"], r.scheduled_step) for r in queued] == [
        ("1", True, "1", 7),
        ("2", False, "2", 8),
    ]
    # The stale group is regenerated: its uid is drawn again, the restored ones are not.
    assert await _drawn(trainer.async_train_dataloader) == ["3", "4", "5", "6", "7"]
    assert trainer.all_metrics["async/resume_restored_complete_groups"] == 1
    assert trainer.all_metrics["async/resume_restored_partial_groups"] == 1
    assert trainer.all_metrics["async/resume_relaunched_trajectories"] == N - 1
    assert trainer.all_metrics["async/resume_dropped_stale_groups"] == 1
    trainer._rollout_journal.close()


def test_only_groups_still_in_the_train_dataset_with_the_same_row_are_reused():
    groups = {g.uid: g for g in [_group(uid, range(N)) for uid in ("same", "changed", "gone")]}
    current = {"same": _row("same"), "changed": {**_row("changed"), "env_extras": {"version": 2}}}

    plan = plan_restore(
        groups,
        consumed_uids=set(),
        resumed_step=9,
        max_staleness_steps=4,
        num_trajectories=N,
        record_exists=bool,
        current_rows=current,
    )

    assert [g.uid for g in plan.complete] == ["same"]
    assert plan.summary()["dropped_not_in_dataset_groups"] == 2


@pytest.mark.asyncio
async def test_a_resume_into_another_environment_set_reuses_none_of_the_removed_groups(tmp_path):
    trainer = _resumable(tmp_path)
    # The resumed run's dataset no longer has prompt 1 (its environment left the mix).
    trainer.train_dataloader = SimpleNamespace(dataset=_Dataset([_row(str(i)) for i in range(8) if i != 1]))

    trainer._restore_rollouts({"0"}, epoch=0)

    assert [r.group.uid for r in trainer._rollouts_to_restore] == ["2"]
    assert trainer.all_metrics["async/resume_dropped_not_in_dataset_groups"] == 1
    trainer._rollout_journal.close()


@pytest.mark.asyncio
async def test_an_empty_journal_skips_scanning_the_train_dataset(tmp_path, monkeypatch):
    trainer = _resumable(tmp_path)
    monkeypatch.setattr(
        trainer, "_train_rows_by_uid", lambda *a, **kw: pytest.fail("should not scan dataset when journal is empty")
    )

    trainer._restore_rollouts({"0"}, epoch=1)

    assert trainer._rollouts_to_restore is None
    trainer._rollout_journal.close()


@pytest.mark.asyncio
async def test_the_resume_staleness_limit_can_be_set_apart_from_the_online_one(tmp_path):
    # Resuming at step 9; groups scheduled at 7 (complete), 8 (partial), 2 (stale under the online limit of 4).
    loose = _resumable(tmp_path / "loose")
    loose.cfg.trainer.fully_async.resumed_rollout_max_staleness_steps = 7
    loose._restore_rollouts({"0"}, epoch=0)
    assert sorted(r.group.uid for r in loose._rollouts_to_restore) == ["1", "2", "3"]
    loose._rollout_journal.close()

    strict = _resumable(tmp_path / "strict")
    strict.cfg.trainer.fully_async.resumed_rollout_max_staleness_steps = 1
    strict._restore_rollouts({"0"}, epoch=0)
    assert [r.group.uid for r in strict._rollouts_to_restore] == ["2"]
    strict._rollout_journal.close()


@pytest.mark.asyncio
async def test_discarding_existing_rollouts_resumes_as_before(tmp_path):
    trainer = _resumable(tmp_path, discard=True)

    trainer._restore_rollouts({"0"}, epoch=0)

    assert trainer._rollouts_to_restore is None
    assert await _drawn(trainer.async_train_dataloader) == ["1", "2", "3", "4", "5", "6", "7"]
    trainer._rollout_journal.close()


@pytest.mark.asyncio
async def test_a_checkpoint_without_the_pointer_resumes_as_before(tmp_path):
    trainer = _resumable(tmp_path)
    trainer._resumed_rollouts = None

    trainer._restore_rollouts({"0"}, epoch=0)

    assert trainer._rollouts_to_restore is None and trainer.all_metrics == {}
    assert await _drawn(trainer.async_train_dataloader) == ["1", "2", "3", "4", "5", "6", "7"]
    trainer._rollout_journal.close()


@pytest.mark.asyncio
async def test_a_generator_that_does_not_journal_resumes_as_before(tmp_path):
    trainer = _resumable(tmp_path, journal=False)

    trainer._restore_rollouts({"0"}, epoch=0)

    assert trainer._rollouts_to_restore is None
    assert await _drawn(trainer.async_train_dataloader) == ["1", "2", "3", "4", "5", "6", "7"]


# --------------------------------------------------------------------------------------
# _generate_group
# --------------------------------------------------------------------------------------


class _Generator:
    """Records what the worker asks of it; fails restored calls when ``fail_restore``."""

    def __init__(self, *, supports_reuse: bool = True, fail_restore: bool = False, fail_generate: bool = False) -> None:
        self.supports_rollout_reuse = supports_reuse
        self.fail_restore = fail_restore
        self.fail_generate = fail_generate
        self.calls: List[Any] = []

    async def _run(self, method: str, input_batch, *, rollout_recorder=None, restored_trajectories=()):
        restored_reps = sorted(t.repetition_id for t in restored_trajectories)
        self.calls.append((method, restored_reps))
        if restored_reps and self.fail_restore:
            raise FileNotFoundError("a record is gone")
        if self.fail_generate:
            raise ValueError("generation failed")
        restored = set(restored_reps)
        if len(restored) == len(input_batch["trajectory_ids"]):
            return "restored"
        for tid in input_batch["trajectory_ids"]:
            if tid.repetition_id not in restored:
                rollout_recorder.trajectory_finished(tid.repetition_id, "new", capture_id=None, record=None)
        return "generated"

    async def generate(self, input_batch, *, rollout_recorder=None, restored_trajectories=()):
        return await self._run(
            "generate", input_batch, rollout_recorder=rollout_recorder, restored_trajectories=restored_trajectories
        )


def _input(uid: str):
    from skyrl.train.generators.utils import prepare_generator_input

    return prepare_generator_input([_row(uid)], N, {}, "env", "train", 9)[0]


def _restored(tmp_path, uid, reps, step=7) -> _RestoredGroup:
    old = RolloutJournal(str(tmp_path / f"old_{uid}"), writer="old")
    _journal_group(old, uid, reps, step=step)
    old.close()
    return _RestoredGroup(replay_journal(str(tmp_path / f"old_{uid}"), epoch=0)[uid], _row(uid), step)


def test_reuses_rollouts_checks_protocol_and_flag():
    assert reuses_rollouts(_Generator(supports_reuse=True))
    assert not reuses_rollouts(_Generator(supports_reuse=False))
    assert not reuses_rollouts(SimpleNamespace(supports_rollout_reuse=True))


@pytest.mark.asyncio
async def test_a_new_group_is_journaled_as_it_generates(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.global_step = 9
    trainer.generator = _Generator()
    assert reuses_rollouts(trainer.generator)

    output, restored = await trainer._generate_group(_input("5"), _row("5"), None, {})
    trainer._rollout_journal.close()

    assert (output, restored) == ("generated", None)
    assert trainer.generator.calls == [("generate", [])]
    group = replay_journal(str(tmp_path / "journal"), epoch=0)["5"]
    assert group.is_complete and group.scheduled_step == 9 and group.row_hash == row_hash(_row("5"))


@pytest.mark.asyncio
async def test_a_restored_complete_group_is_recomposed_with_its_scheduled_step(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.generator = _Generator()

    output, restored = await trainer._generate_group(_input("1"), _row("1"), _restored(tmp_path, "1", range(N)), {})
    trainer._rollout_journal.close()

    assert (output, restored.scheduled_step) == ("restored", 7)
    assert trainer.generator.calls == [("generate", list(range(N)))]
    # The new journal holds it too.
    assert replay_journal(str(tmp_path / "journal"), epoch=0)["1"].is_complete


@pytest.mark.asyncio
async def test_a_restored_partial_group_relaunches_only_its_missing_trajectories(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.global_step = 9
    trainer.generator = _Generator()

    output, restored = await trainer._generate_group(_input("2"), _row("2"), _restored(tmp_path, "2", [0, 2]), {})
    trainer._rollout_journal.close()

    assert (output, restored.scheduled_step) == ("generated", 7)
    assert trainer.generator.calls == [("generate", [0, 2])]
    group = replay_journal(str(tmp_path / "journal"), epoch=0)["2"]
    assert {rep: t.scheduled_step for rep, t in group.trajectories.items()} == {0: 7, 2: 7, 1: 9, 3: 9}


@pytest.mark.asyncio
async def test_a_restored_group_that_fails_is_regenerated(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.global_step = 9
    trainer.generator = _Generator(fail_restore=True)

    output, restored = await trainer._generate_group(_input("1"), _row("1"), _restored(tmp_path, "1", range(N)), {})
    trainer._rollout_journal.close()

    assert (output, restored) == ("generated", None)
    assert trainer.generator.calls == [("generate", list(range(N))), ("generate", [])]
    assert trainer.all_metrics[RESTORE_FAILED_METRIC] == 1


@pytest.mark.asyncio
async def test_a_regeneration_error_propagates(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.global_step = 9
    trainer.generator = _Generator(fail_generate=True)

    with pytest.raises(ValueError, match="generation failed"):
        await trainer._generate_group(_input("2"), _row("2"), _restored(tmp_path, "2", [0, 2]), {})
    trainer._rollout_journal.close()
    assert trainer.all_metrics[RESTORE_FAILED_METRIC] == 1


def test_no_journal_when_journaling_is_off(tmp_path):
    trainer = _trainer(tmp_path, journal=False)
    trainer.generator = _Generator()
    trainer.cfg.trainer.export_path = str(tmp_path / "export")
    assert trainer._open_rollout_journal() is not None
    trainer.cfg.trainer.fully_async.journal_rollouts = False
    assert trainer._open_rollout_journal() is None


@pytest.mark.asyncio
async def test_the_worker_takes_restored_groups_before_drawing_prompts(tmp_path, monkeypatch):
    import skyrl.train.fully_async_trainer as module
    from skyrl.train.utils.async_utils import BackgroundFailure

    trainer = _trainer(tmp_path)
    trainer.global_step = 9
    trainer.cfg.generator.inference_engine = SimpleNamespace(backend="vllm")
    trainer.cfg.generator.sampling_params = SimpleNamespace()
    trainer.cfg.environment = SimpleNamespace(env_class="env")
    trainer.generator = _Generator()
    rows = StatefulDataLoader([[_row(str(i))] for i in range(8)], batch_size=1, collate_fn=lambda batch: batch[0])
    trainer.async_train_dataloader = _AsyncDataloader(rows, mini_batch_size=2)
    trainer._rollouts_to_restore = deque([_restored(tmp_path, "1", range(N), step=7)])
    trainer.async_train_dataloader.reserve_uids({"1"})
    trainer._staleness_manager = SimpleNamespace(
        acquire_submission_slot=_noop, on_rollout_accepted=_noop, on_rollout_rejected=_noop
    )
    monkeypatch.setattr(module, "get_sampling_params_for_backend", lambda backend, params: {})
    buffer: asyncio.Queue = asyncio.Queue()
    try:
        await asyncio.wait_for(trainer._run_generate_for_a_group_loop(buffer, BackgroundFailure()), timeout=10)
    finally:
        trainer._rollout_journal.close()

    groups = [buffer.get_nowait() for _ in range(buffer.qsize())]
    assert [(g.uid, g.global_step_when_scheduled, g.generator_output) for g in groups[:2]] == [
        ("1", 7, "restored"),
        ("0", 9, "generated"),
    ]
    assert "1" not in [g.uid for g in groups[1:]] and len(groups) == 8
    assert groups[0].group_completion_time_s is None and groups[1].group_completion_time_s is not None


async def _noop():
    return None
