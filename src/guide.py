"""The labelling sitting, as steps in order, highest value first: batch,
contested, guests, turns, apply.

Pure: takes the reads the console already has and returns the plan; I/O is
in `management.py`.
"""
from dataclasses import dataclass, field

# A person in this many episodes or fewer is a GUEST: their print is one
# context's acoustics, so they are named at the episode, not the corpus.
GUEST_EPISODES = 2

# Clusters shown as evidence under a batch row, so a confirm has a reference
# to check; the rest are counted.
EVIDENCE = 6


@dataclass(frozen=True)
class Step:
    kind: str          # batch | contested | guests | turns | apply
    label: str
    count: int
    hours: float
    items: list = field(default_factory=list)
    hint: str = ""


def _evidence(c: dict) -> dict:
    return {"cluster_id": c["cluster_id"],
            "hours": round(float(c.get("hours") or 0.0), 2),
            "episodes": int(c.get("content_count") or 0),
            "share": c.get("share"), "score": c.get("score"),
            "sample": c.get("sample"), "crops": c.get("crops") or []}


def plan(people: list[dict], clusters: list[dict], turns: list[dict],
         labels_waiting: int, clusters_as_of: str | None) -> dict:
    """Each step's `items` is what the screen renders directly, capped."""
    batch, guests = [], []
    for p in people:
        eps = sum(int(c.get("content_count") or 0) for c in p.get("clusters", []))
        row = {"name": p["name"], "clusters": len(p.get("clusters", [])),
               "hours": round(float(p.get("gain_hours") or 0.0), 2), "episodes": eps,
               "cluster_ids": [c["cluster_id"] for c in p.get("clusters", [])],
               "evidence": [_evidence(c) for c in p.get("clusters", [])[:EVIDENCE]],
               "more": max(0, len(p.get("clusters", [])) - EVIDENCE)}
        (guests if eps <= GUEST_EPISODES else batch).append(row)
    batch.sort(key=lambda r: -r["hours"]); guests.sort(key=lambda r: -r["hours"])

    contested = [{"cluster_id": c["cluster_id"], "hours": round(float(c.get("hours") or 0), 2),
                  "names": [c.get("named_mostly")] + [r["name"] for r in c.get("rivals", [])[:1]]}
                 for c in clusters if c.get("mixed")]
    contested.sort(key=lambda r: -r["hours"])

    turn_rows = [{"content_id": t["content_id"], "external_id": t["external_id"],
                  "title": t["title"], "cluster_id": t.get("cluster_id"),
                  "start_pos": t["start_pos"], "duration": round(float(t["duration"]), 1),
                  "words": t.get("words") or ""} for t in turns]

    steps = [
        Step("batch", "Confirm people the prints already agree on",
             len(batch), round(sum(r["hours"] for r in batch), 1), batch[:12],
             "One decision names every cluster that votes them. This is where the hours are."),
        Step("contested", "Decide the clusters that hold two people",
             len(contested), round(sum(r["hours"] for r in contested), 1), contested[:12],
             "Do not name these. Say they are two people, and the queue stops asking."),
        Step("guests", "Name guests from the episode they are in",
             len(guests), round(sum(r["hours"] for r in guests), 1), guests[:12],
             "A guest owns most of one episode and almost none of the corpus. Name them there."),
        Step("turns", "Name the longest turns nobody has named",
             len(turn_rows), round(sum(t["duration"] for t in turn_rows) / 3600, 2), turn_rows[:12],
             "One stretch, one question. Long turns are the ones a transcript can identify."),
        Step("apply", "Teach the archive what this sitting taught you",
             labels_waiting, 0.0, [],
             "Learns a voice for everyone you named, then re-attaches names where your labels are."),
    ]
    return {"clusters_as_of": clusters_as_of, "labels_waiting": labels_waiting,
            "steps": [s.__dict__ for s in steps]}
