"""Vote every cluster once and store the result, so review reads a table
(`review._Facts`) instead of recomputing from raw rows.

Corpus scope, re-run after anything that changes the answer, including a label.
"""
from datetime import datetime, timezone

from .. import review
from .base import StageContext, register

#: Members voting per cluster.
SAMPLE = 200


def vote(store, cfg, modality: str, log=print) -> int:
    # Stamped BEFORE the read: `computed_at` excludes work finished since the
    # snapshot, so it must be the moment the rows were read, or a label made
    # during the read is re-offered. The generation is checked again after the
    # read; a `cluster` run committing mid-read would leave rows describing two
    # sets of ids, so that is refused rather than written.
    gen = _generation(store, modality)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = review.compute_rollup(store, cfg, modality, sample=SAMPLE)
    after = _generation(store, modality)
    if after != gen:
        raise RuntimeError(
            f"vote_clusters {modality}: the clustering changed while the vote was "
            f"computed (generation {gen} -> {after}); the rows describe ids that no "
            f"longer exist and were not written")
    n = store.replace_cluster_votes(modality, rows, now, generation_run_id=gen)
    voted = sum(1 for r in rows if r["vote_name"])
    log(f"  vote_clusters {modality}: {n:,} clusters written, {voted:,} with a vote"
        f" (generation {gen})")
    return n


def _generation(store, modality: str) -> int | None:
    """The done `cluster` / `cluster_faces` run the modality's ids belong to,
    or None where the store has no ledger (a fixture)."""
    if not hasattr(store, "clustering_state"):
        return None
    g = store.clustering_state(modality).get("generation")
    return int(g["run_id"]) if g else None


@register("vote_clusters")
def run(ctx: StageContext) -> None:
    for modality in ("voice", "face"):
        vote(ctx.store, ctx.cfg, modality, log=ctx.log)
