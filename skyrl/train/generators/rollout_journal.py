"""Which finished rollouts belong to which group, journaled as they finish, so a resume can reuse them.

Fully async training checkpoints only which prompts (group uids) trained. Groups that were generating,
or generated but not yet trained, are lost on a crash, even though a skycap generator already wrote
every finished trajectory to its record directory. This journal records one JSON object per finished
trajectory under ``<export_path>/rollout_journal/part-<writer>.jsonl``:

- ``uid``, ``epoch``, ``gen`` (group generation id), ``n`` (group size), ``row_hash`` (prompt digest),
- ``step`` (scheduled step), ``done_step`` (finish step: newest policy any token can come from),
- ``rep`` (repetition id), ``capture_id``, ``record`` (skycap record document path, or null when masked),
- ``outcome`` (JSON-serializable generator outcome without samples).

Each process appends to its own part file, written and fsynced in batches by a background thread, so a
hard crash loses at most the last lines (a truncated last line is skipped on replay). On resume,
``replay_journal`` rebuilds the resumed epoch's unconsumed groups and ``plan_restore`` filters them into
complete and partial groups to reuse. A generator opts in via ``ReusableRolloutGenerator``.
"""

import hashlib
import json
import os
import queue
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    runtime_checkable,
)

from loguru import logger

from skyrl.train.generators.base import GeneratorInput, GeneratorOutput

#: The journal's directory under ``trainer.export_path``.
JOURNAL_DIR_NAME = "rollout_journal"


def row_hash(row: Any) -> str:
    """Short content digest of a dataloader row, to check whether a resumed dataset still has the same prompt."""
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:32]


@dataclass(frozen=True)
class JournaledTrajectory:
    """One trajectory's final outcome, as journaled when it finished."""

    repetition_id: int
    # The global step its group was scheduled at.
    scheduled_step: int
    # The global step it finished at: none of its tokens come from a newer policy.
    completed_step: int
    # The skycap trajectory whose record holds its samples, and that record's document; None when the
    # outcome captured nothing to train (a masked rollout).
    capture_id: Optional[str]
    record: Optional[str]
    # Generator-defined JSON-serializable outcome without samples.
    outcome: Any


@dataclass
class JournaledGroup:
    """A group's journaled finished trajectories."""

    uid: str
    epoch: int
    num_trajectories: int
    row_hash: str
    generation: str = ""
    trajectories: Dict[int, JournaledTrajectory] = field(default_factory=dict)

    @property
    def scheduled_step(self) -> int:
        """The oldest step any of its finished trajectories was scheduled at."""
        return min(t.scheduled_step for t in self.trajectories.values())

    @property
    def completed_step(self) -> int:
        """The newest step any of its finished trajectories finished at."""
        return max(t.completed_step for t in self.trajectories.values())

    @property
    def is_complete(self) -> bool:
        return len(self.trajectories) == self.num_trajectories


class GroupRecorder:
    """Journals a group's trajectories as they finish; a generator gets one per group it generates."""

    def __init__(
        self,
        journal: "RolloutJournal",
        uid: str,
        epoch: int,
        scheduled_step: int,
        num_trajectories: int,
        row_hash_value: str,
        generation: str,
    ) -> None:
        self._journal = journal
        self.uid = uid
        self.epoch = epoch
        self.scheduled_step = scheduled_step
        self.num_trajectories = num_trajectories
        self.row_hash = row_hash_value
        self.generation = generation

    def trajectory_finished(
        self, repetition_id: int, outcome: Any, *, capture_id: Optional[str], record: Optional[str]
    ) -> None:
        """Journal a trajectory's final outcome once it is final.

        ``outcome`` is a JSON-serializable dict/value without samples (the samples are read back from
        ``record``, the path of its skycap record document). ``capture_id`` and ``record`` are None for
        an outcome that captured nothing to train.
        """
        self._journal._trajectory_finished(self, repetition_id, outcome, capture_id, record)


@runtime_checkable
class ReusableRolloutGenerator(Protocol):
    """A skycap generator whose finished trajectories a resume can reuse.

    ``generate`` accepts ``rollout_recorder`` (a ``GroupRecorder`` called as each trajectory finishes) and
    ``restored_trajectories`` (trajectories that already finished before the resume: only the missing
    repetitions run, and when every repetition is restored the group is rebuilt directly from their records).
    """

    supports_rollout_reuse: bool

    async def generate(
        self,
        input_batch: GeneratorInput,
        *,
        rollout_recorder: Optional[GroupRecorder] = None,
        restored_trajectories: Sequence[JournaledTrajectory] = (),
        **generate_kwargs: Any,
    ) -> GeneratorOutput: ...


def reuses_rollouts(generator: Any) -> bool:
    """Whether ``generator`` journals its rollouts and can restore them (``ReusableRolloutGenerator``)."""
    return isinstance(generator, ReusableRolloutGenerator) and bool(generator.supports_rollout_reuse)


class RolloutJournal:
    """This process's part of the journal in ``journal_dir``: lines are queued and a thread appends them."""

    def __init__(
        self, journal_dir: str, writer: Optional[str] = None, current_step: Optional[Callable[[], int]] = None
    ) -> None:
        """``current_step`` returns the trainer's global step, journaled as each trajectory's ``done_step``;
        without it, a trajectory counts as finishing at the step its group was scheduled at."""
        self.journal_dir = os.path.abspath(journal_dir)
        self._current_step = current_step
        os.makedirs(self.journal_dir, exist_ok=True)
        # A part per process start, so a restarted run never appends to a part its crash may have truncated.
        # Named start time first: replay reads parts in name order, and a later generation/line wins.
        self._writer_id = writer or f"{time.time_ns():020d}-{socket.gethostname()}-{os.getpid()}"
        self.path = os.path.join(self.journal_dir, f"part-{self._writer_id}.jsonl")
        self._file = open(self.path, "a", encoding="utf-8")
        self._gen_seq = 0
        self._gen_lock = threading.Lock()
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._failed = False
        self._thread = threading.Thread(target=self._write_forever, name="skyrl-rollout-journal", daemon=True)
        self._thread.start()

    def _next_generation(self) -> str:
        with self._gen_lock:
            self._gen_seq += 1
            return f"{self._writer_id}:{self._gen_seq}"

    def recorder(
        self, uid: str, *, epoch: int, scheduled_step: int, num_trajectories: int, row_hash_value: str
    ) -> GroupRecorder:
        """Return a recorder for a newly started group (writes nothing until a trajectory finishes)."""
        return GroupRecorder(
            self, uid, epoch, scheduled_step, num_trajectories, row_hash_value, self._next_generation()
        )

    def resume_group(self, group: JournaledGroup, *, scheduled_step: int) -> GroupRecorder:
        """Journal a restored group's kept trajectories under a fresh generation id so this journal alone
        describes it; returns the recorder for any trajectories relaunched at ``scheduled_step``."""
        generation = self._next_generation()
        recorder = GroupRecorder(
            self, group.uid, group.epoch, scheduled_step, group.num_trajectories, group.row_hash, generation
        )
        for trajectory in group.trajectories.values():
            self._append(
                _trajectory_line(
                    recorder,
                    trajectory.repetition_id,
                    trajectory.outcome,
                    trajectory.capture_id,
                    trajectory.record,
                    scheduled_step=trajectory.scheduled_step,
                    completed_step=trajectory.completed_step,
                )
            )
        return recorder

    def flush(self) -> None:
        """Block until every line queued so far is written."""
        self._lines.join()

    def close(self) -> None:
        """Write what is queued and stop the writer. Idempotent."""
        if self._thread.is_alive():
            self._lines.put(None)
            self._thread.join()

    def _trajectory_finished(
        self,
        recorder: GroupRecorder,
        repetition_id: int,
        outcome: Any,
        capture_id: Optional[str],
        record: Optional[str],
    ) -> None:
        completed_step = self._current_step() if self._current_step is not None else recorder.scheduled_step
        self._append(
            _trajectory_line(
                recorder,
                repetition_id,
                outcome,
                capture_id,
                record,
                scheduled_step=recorder.scheduled_step,
                completed_step=completed_step,
            )
        )

    def _append(self, line: Dict[str, Any]) -> None:
        self._lines.put(json.dumps(line, separators=(",", ":")) + "\n")

    def _write_forever(self) -> None:
        try:
            while True:
                items = [self._lines.get()]
                while True:
                    try:
                        items.append(self._lines.get_nowait())
                    except queue.Empty:
                        break
                pending = [item for item in items if item is not None]
                self._write(pending)
                for _ in items:
                    self._lines.task_done()
                if None in items:
                    return
        finally:
            self._file.close()

    def _write(self, lines: List[str]) -> None:
        if not lines:
            return
        try:
            self._file.write("".join(lines))
            self._file.flush()
            os.fsync(self._file.fileno())
        except OSError as error:
            # The journal only saves work on resume: a failed write must not fail training.
            if not self._failed:
                logger.error(f"rollout journal: writing {self.path} failed, resuming may regenerate: {error}")
            self._failed = True


def _trajectory_line(
    recorder: GroupRecorder,
    repetition_id: int,
    outcome: Any,
    capture_id: Optional[str],
    record: Optional[str],
    *,
    scheduled_step: int,
    completed_step: int,
) -> Dict[str, Any]:
    return {
        "uid": recorder.uid,
        "epoch": recorder.epoch,
        "gen": recorder.generation,
        "n": recorder.num_trajectories,
        "row_hash": recorder.row_hash,
        "step": scheduled_step,
        "done_step": completed_step,
        "rep": repetition_id,
        "capture_id": capture_id,
        "record": record,
        "outcome": outcome,
    }


def _parsed(line: str, path: str, number: int, last: bool) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        # Expected of a part's last line, whose write a crash cut short.
        if not last:
            logger.warning(f"rollout journal: skipping unreadable line {number} of {path}")
        return None
    return parsed if isinstance(parsed, dict) else None


def _part_paths(journal_dir: str) -> List[str]:
    """The journal's parts, oldest first (their names start with the writer's start time)."""
    return [
        os.path.join(journal_dir, name)
        for name in sorted(os.listdir(journal_dir))
        if name.startswith("part-") and name.endswith(".jsonl")
    ]


def _journal_lines(journal_dir: str) -> Iterator[Dict[str, Any]]:
    """Every part's lines, in order within each part, skipping the ones that don't parse."""
    for path in _part_paths(journal_dir):
        with open(path, encoding="utf-8") as f:
            previous, number = None, 0
            for number, line in enumerate(f):
                if previous is not None and (parsed := _parsed(previous, path, number, last=False)) is not None:
                    yield parsed
                previous = line
            if previous is not None and (parsed := _parsed(previous, path, number + 1, last=True)) is not None:
                yield parsed


def replay_journal(
    journal_dir: str, *, epoch: int, skip_uids: AbstractSet[str] = frozenset()
) -> Dict[str, JournaledGroup]:
    """The groups of ``epoch`` with at least one finished trajectory, by uid.

    ``skip_uids`` (the checkpoint's consumed uids) are left out as lines are read, so a long run's trained
    groups are never held. Parts are read oldest first; when a later generation (``gen``) of the same group
    appears (a restore journaling it again, or its regeneration), it supersedes the earlier one so two
    generations are never mixed.
    """
    groups: Dict[str, JournaledGroup] = {}
    for line in _journal_lines(journal_dir):
        if line.get("epoch") != epoch or line.get("uid") in skip_uids:
            continue
        uid = line["uid"]
        generation = line.get("gen", "")
        group = groups.get(uid)
        if group is None or group.generation != generation:
            group = JournaledGroup(uid, epoch, line["n"], line["row_hash"], generation)
            groups[uid] = group
        group.trajectories[line["rep"]] = JournaledTrajectory(
            repetition_id=line["rep"],
            scheduled_step=line["step"],
            completed_step=line["done_step"],
            capture_id=line["capture_id"],
            record=line["record"],
            outcome=line["outcome"],
        )
    return groups


@dataclass
class RestorePlan:
    """What ``plan_restore`` made of the journaled groups."""

    # Every trajectory finished: recomposed from the records.
    complete: List[JournaledGroup] = field(default_factory=list)
    # Some finished: only the others are relaunched.
    partial: List[JournaledGroup] = field(default_factory=list)
    # Already trained (or dropped) at the checkpoint, of the groups not skipped on replay.
    consumed: int = 0
    # Every readable trajectory was too stale to reuse: regenerated.
    stale: int = 0
    # Finished trajectories too stale to reuse: relaunched.
    stale_trajectories: int = 0
    # Finished trajectories whose record is gone, or whose group had a different size: relaunched.
    unreadable_trajectories: int = 0
    # Not in the resumed run's train dataset, or its prompt row there differs: not reused.
    not_in_dataset: int = 0

    @property
    def relaunched_trajectories(self) -> int:
        return sum(group.num_trajectories - len(group.trajectories) for group in self.partial)

    @property
    def restored_uids(self) -> Set[str]:
        return {group.uid for group in self.complete + self.partial}

    def summary(self) -> Dict[str, int]:
        return {
            "restored_complete_groups": len(self.complete),
            "restored_partial_groups": len(self.partial),
            "relaunched_trajectories": self.relaunched_trajectories,
            "dropped_stale_groups": self.stale,
            "dropped_stale_trajectories": self.stale_trajectories,
            "unreadable_trajectories": self.unreadable_trajectories,
            "dropped_not_in_dataset_groups": self.not_in_dataset,
        }


def plan_restore(
    groups: Dict[str, JournaledGroup],
    *,
    consumed_uids: Set[str],
    resumed_step: int,
    max_staleness_steps: int,
    num_trajectories: int,
    record_exists: Callable[[str], bool] = os.path.exists,
    current_rows: Optional[Mapping[str, Any]] = None,
) -> RestorePlan:
    """Sort the journaled groups of the resumed epoch into what a resume at ``resumed_step`` reuses.

    A group is reused unless the checkpoint consumed its uid. Each finished trajectory is reused only if every
    token is within ``max_staleness_steps`` of ``resumed_step`` in both directions (scheduled no more than that
    before it, finished no more than that after it) and its record exists (or it captured nothing). A stale or
    unreadable trajectory is relaunched; a group whose size differs from ``num_trajectories`` reuses nothing. With
    ``current_rows`` (the resumed run's train dataset rows, by uid), a group whose uid is absent or whose row
    digest differs is not reused. Both lists are oldest first.
    """
    plan = RestorePlan()
    for group in groups.values():
        if group.uid in consumed_uids:
            plan.consumed += 1
            continue
        if current_rows is not None and (
            group.uid not in current_rows or row_hash(current_rows[group.uid]) != group.row_hash
        ):
            plan.not_in_dataset += 1
            continue
        if group.num_trajectories != num_trajectories:
            plan.unreadable_trajectories += len(group.trajectories)
            continue
        readable = {
            rep: t
            for rep, t in group.trajectories.items()
            if rep < num_trajectories and (t.capture_id is None or (t.record is not None and record_exists(t.record)))
        }
        plan.unreadable_trajectories += len(group.trajectories) - len(readable)
        fresh = {
            rep: t
            for rep, t in readable.items()
            if resumed_step - t.scheduled_step <= max_staleness_steps
            and t.completed_step - resumed_step <= max_staleness_steps
        }
        plan.stale_trajectories += len(readable) - len(fresh)
        group.trajectories = fresh
        if not fresh:
            if readable:
                plan.stale += 1
        elif group.is_complete:
            plan.complete.append(group)
        else:
            plan.partial.append(group)
    plan.complete.sort(key=lambda g: g.scheduled_step)
    plan.partial.sort(key=lambda g: g.scheduled_step)
    return plan
