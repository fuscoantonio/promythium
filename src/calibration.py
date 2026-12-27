"""What the archive has learned from the operator's labels, and how far along it is.

Two facts, kept apart because they go stale independently: when the clusters on screen
were produced (`cluster` / `cluster_faces`, what matters while labelling), and when
labels were applied (`build_prints`, and whether `attribute` has caught up behind it).

Pure: takes run times and totals and returns a report, with no I/O; `management.py` does
the I/O. Called a pass, never "recalibration": `calibrate` already means measured
precision on held-out content.
"""
from dataclasses import dataclass, field

#: The voice chain, in the order it runs. `attribute` is the only per-content step, and
#: the only one that can report real progress.
VOICE_STEPS: tuple[tuple[str, str], ...] = (
    ("cluster", "Regroup voices"),
    ("build_prints", "Learn each voice"),
    ("attribute", "Re-attach names to speech"),
    ("vote_clusters", "Vote every cluster for review"),
    ("settle_by_vote", "Settle names a whole cluster agrees on"),
    ("entity_stats", "Recompute each person's numbers"),
)

#: The face chain. Separate because it settles on its own clock: a voice label does not
#: make a face cluster stale.
FACE_STEPS: tuple[tuple[str, str], ...] = (
    ("cluster_faces", "Regroup faces"),
    ("build_faceprints", "Learn each face"),
    ("identify_faces", "Name faces from the gallery"),
    ("vote_clusters", "Vote every cluster for review"),
    ("link_identities", "Carry names from voices to faces"),
)

#: Steps that run once over the whole archive rather than once per content.
PER_CONTENT = {"attribute", "identify_faces"}


@dataclass(frozen=True)
class Step:
    stage: str
    label: str
    state: str                    # done | running | queued
    done: int = 0
    total: int = 0
    finished_at: str | None = None


@dataclass(frozen=True)
class Pass:
    modality: str
    phase: str                    # idle | running
    steps: list[Step] = field(default_factory=list)
    started_at: str | None = None
    #: When the clusters an operator is looking at were produced.
    clusters_as_of: str | None = None
    #: When the last label reached the prints.
    labels_applied_at: str | None = None
    #: A person has labelled since then and nothing has carried it yet.
    labels_waiting: bool = False
    labels_waiting_since: str | None = None
    labels_waiting_count: int | None = None


def baseline_for(steps_def, stage: str, corpus: dict[str, str]) -> str | None:
    """When the work a per-content step must redo was made stale.

    Not the head of the chain: `attribute` is stale because the prints moved, so its
    progress counts from `build_prints`, not `cluster`; counting from the head
    overstates progress. The latest finish among the corpus steps before this one in its
    chain, so the answer moves whenever any input does.
    """
    latest = None
    for other, _label in steps_def:
        if other == stage:
            break
        if other in PER_CONTENT:
            continue
        when = corpus.get(other)
        if when and (latest is None or when > latest):
            latest = when
    return latest


def _since(counts: dict[str, int], stage: str) -> int:
    return counts.get(stage, 0)


def pass_state(modality: str, corpus: dict[str, str],
               done_since_head: dict[str, int], total_content: int,
               human_touch: str | None,
               labels_waiting_count: int | None = None) -> Pass:
    """Build one modality's report.

    `corpus` is {stage: latest finished_at} for the corpus-wide steps. `done_since_head`
    is {stage: how many contents finished this stage since the pass's head ran}, only
    meaningful for `PER_CONTENT` steps. `human_touch` is when a person last labelled or
    judged this modality.

    A step is `done` when it finished after the step before it; `running` when the step
    before it has finished and it has not; `queued` otherwise. Derived from the same
    timestamps the scheduler plans from, so the page cannot disagree with the
    dispatcher.
    """
    steps_def = VOICE_STEPS if modality == "voice" else FACE_STEPS
    head = steps_def[0][0]
    head_at = corpus.get(head)

    out: list[Step] = []
    previous = head_at
    phase = "idle"
    # Only the first step that has not landed is running; everything behind it is
    # queued.
    blocked = False
    for stage, label in steps_def:
        mine = corpus.get(stage)
        if stage in PER_CONTENT:
            done = _since(done_since_head, stage)
            finished = bool(total_content) and done >= total_content
        else:
            # A corpus step is current when it ran after the one before it. The
            # head has nothing before it, so its own run is the whole test.
            finished = bool(mine) and (stage == head or previous is None
                                       or mine >= previous)
            done = 0

        if finished and not blocked:
            state = "done"
            if mine:
                previous = mine
        elif blocked or not previous:
            state = "queued"
            blocked = True
        else:
            state = "running"
            phase = "running"
            blocked = True

        out.append(Step(stage, label, state, done,
                        total_content if stage in PER_CONTENT else 0, mine))

    prints = corpus.get("build_prints" if modality == "voice" else "build_faceprints")
    waiting = bool(human_touch) and (prints is None or human_touch > prints)
    return Pass(modality=modality, phase=phase, steps=out, started_at=head_at,
                clusters_as_of=head_at, labels_applied_at=prints,
                labels_waiting=waiting,
                labels_waiting_since=human_touch if waiting else None,
                labels_waiting_count=labels_waiting_count if waiting else 0)


def as_dict(p: Pass) -> dict:
    return {"modality": p.modality, "phase": p.phase,
            "started_at": p.started_at, "clusters_as_of": p.clusters_as_of,
            "labels_applied_at": p.labels_applied_at,
            "labels_waiting": p.labels_waiting,
            "labels_waiting_since": p.labels_waiting_since,
            "labels_waiting_count": p.labels_waiting_count,
            "steps": [{"stage": s.stage, "label": s.label, "state": s.state,
                       "done": s.done, "total": s.total,
                       "finished_at": s.finished_at} for s in p.steps]}
