"""Link per-content voices into workspace-global clusters.

Two-stage, which is what makes it scale: average each (content, local_label)
pair's embeddings first, then cluster those vectors; clustering every turn is
O(N^2) on millions of rows. COMPLETE linkage, because average linkage chains
different people together. Workspace-scoped, never per collection: the same
person appears across collections and per-collection clusters never merge.
"""
from collections import defaultdict

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .. import linkage as linkage_mod
from .base import StageContext, register


def local_identities(store, modality="voice"):
    """Average embeddings per (content_id, local_label) -> one vector each.
    -> (keys, matrix, seconds per key, vectors per key).
    """
    acc, dur = defaultdict(list), defaultdict(float)
    for obs, vec in store.iter_observations(modality=modality, with_embedding=True):
        if vec is None:
            continue
        key = (obs.content_id, obs.local_label)
        acc[key].append(vec)
        dur[key] += obs.end_pos - obs.start_pos
    keys, mat = [], []
    for key, embs in acc.items():
        v = np.mean(np.stack(embs), axis=0)
        keys.append(key)
        mat.append(v / (np.linalg.norm(v) + 1e-9))
    # kept on the centroid row: a centroid over 12 turns and one over 300 are
    # not the same kind of evidence
    counts = {key: len(embs) for key, embs in acc.items()}
    return keys, (np.stack(mat) if mat else np.zeros((0, 0))), dur, counts


@register("cluster")
def run(ctx: StageContext) -> None:
    _cluster_modality(ctx, "voice")


@register("cluster_faces")
def run_faces(ctx: StageContext) -> None:
    _cluster_modality(ctx, "face")


def _cluster_modality(ctx: StageContext, modality: str) -> None:
    c = ctx.cfg.section("cluster")
    keys, X, dur, counts = local_identities(ctx.store, modality)
    if len(keys) < 2:
        ctx.log(f"  cluster: need at least 2 {modality} groups")
        return

    # Voice and face embeddings are different spaces: a distance that
    # separates speakers does not separate faces.
    distance = c.get(f"distance_{modality}", c["distance"])
    method = c.get("method", "complete")
    # The lease thread cannot run while a long C call holds the GIL, so the
    # work beats from inside.
    beat = _beater(ctx)
    if method == "complete":
        # Only pairs within the cut can matter to complete linkage, so the
        # all-pairs matrix is never built (see src/linkage.py).
        u, v, d = linkage_mod.neighbour_pairs(X, distance, beat=beat)
        labels = linkage_mod.complete_labels(len(keys), u, v, d, beat=beat)
        st = getattr(beat, "state", None) if beat else None
        ctx.log(f"  cluster {len(keys):,} per-content {modality} groups over "
                f"{len(u):,} pairs within {distance}"
                + (f" ({st['beats']:,} heartbeats"
                   + (", GAVE UP" if st["gave_up"] else "")
                   + (", CLAIM LOST" if st["lost"] else "") + ")" if st else ""))
    else:
        # The reduction above holds only for complete linkage.
        Z = linkage(pdist(X, metric="cosine"), method=method)
        labels = fcluster(Z, t=distance, criterion="distance")

    ctx.store.set_clusters([(cid, label, int(cluster))
                            for (cid, label), cluster in zip(keys, labels)],
                           modality=modality)
    # Stamped with this run: the generation these cluster ids belong to.
    if hasattr(ctx.store, "replace_group_centroids"):
        ctx.store.replace_group_centroids(modality, [
            {"content_id": cid, "local_label": label, "cluster_id": int(cluster),
             "vec": X[i], "n_vectors": counts.get((cid, label), 0), "secs": dur.get((cid, label), 0.0)}
            for i, ((cid, label), cluster) in enumerate(zip(keys, labels))],
            generation_run_id=getattr(ctx, "run_id", None))
    ctx.log(f"  cluster {len(keys)} per-content {modality} groups -> "
            f"{len(set(labels))} global clusters (distance={distance})")


def _beater(ctx: StageContext, retries: int = 3):
    """-> a callable that tells the ledger this run is still going, or None
    where there is no run (a test calling the stage directly).

    Failures are logged, never swallowed: only `retries` in a row give up,
    and a lost claim is reported while the stage still runs, since the result
    will be refused at the fence.
    """
    run_id = getattr(ctx, "run_id", None)
    if run_id is None or not hasattr(ctx.store, "heartbeat"):
        return None
    log = getattr(ctx, "log", print)
    warn = getattr(log, "warning", log)
    err = getattr(log, "error", log)
    state = {"failures": 0, "beats": 0, "gave_up": False, "lost": False}

    def beat() -> None:
        if state["gave_up"]:
            return
        try:
            alive = ctx.store.heartbeat(run_id)
        except Exception as exc:              # noqa: BLE001
            state["failures"] += 1
            # a broken connection is the common cause; the next beat gets a
            # fresh one
            release = getattr(ctx.store, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:             # noqa: BLE001
                    pass
            warn(f"  cluster: heartbeat failed ({state['failures']}/{retries}): "
                 f"{type(exc).__name__}: {exc}")
            if state["failures"] >= retries:
                state["gave_up"] = True
                err(f"  cluster: giving up on the heartbeat after {state['failures']} "
                    f"failures; the lease will expire under work that is still running")
            return
        # only False means the claim was taken; None asserts nothing
        if alive is False and not state["lost"]:
            state["lost"] = True
            err(f"  cluster: run {run_id}'s claim was lost: the sweep or another "
                f"holder took it; this pass's result will be refused at the fence")
        state["failures"] = 0
        state["beats"] += 1

    beat.state = state                        # type: ignore[attr-defined]
    return beat
