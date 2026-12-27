"""Settle the flagged claims of a cluster whose turns all vote one person.

Many turns that all pick the same print are evidence the per-turn score lacks.
Open clusters are settled when the vote is confident, and the verdict is
recorded on the cluster. Retired (human-named) clusters are settled only when
the vote also names the person who holds the cluster, and get no verdict,
since a person named them. It teaches nothing: `build_prints` reads human
methods only, and the next human label re-runs attribution.
"""
from .. import review
from .base import StageContext, register

VERDICT = "settled_by_vote"


def settle(store, cfg, modality: str, log=print, sample: int | None = 200) -> dict:
    facts = review._Facts(store, cfg, modality, sample=sample)
    open_rows, retired = review._split_clusters(store, cfg, modality, facts)
    # The vote decodes `sample` vectors per cluster, so only clusters with a
    # flagged claim are worth voting on.
    pending = store.clusters_with_flagged_claims(modality)
    retired = {cid: was for cid, was in retired.items() if cid in pending}
    out = {"modality": modality, "clusters": 0, "claims": 0,
           "agreed_clusters": 0, "agreed_claims": 0}
    if not open_rows and not retired:
        return out
    hints = facts.hints({r[0] for r in open_rows} | set(retired))
    ids = {name: eid for eid, name in store.entity_names().items() if name}
    for cluster_id, _extent, _n_content, _n_obs in open_rows:
        hint = hints.get(cluster_id)
        if review.bucket(hint, cfg) != "confident":
            continue
        eid = ids.get(hint["name"])
        if eid is None:
            continue
        n = store.settle_cluster_claims(cluster_id, eid, modality)
        if n:
            store.set_cluster_verdict(cluster_id, modality, VERDICT, hint["name"])
            out["clusters"] += 1
            out["claims"] += n
    for cluster_id, was in retired.items():
        hint = hints.get(cluster_id)
        if review.bucket(hint, cfg) != "confident":
            continue
        if hint["name"] != was.get("top_name"):
            continue
        if (was.get("top_share") or 0.0) < review.MIXED_BELOW:
            continue
        eid = ids.get(hint["name"])
        if eid is None:
            continue
        n = store.settle_cluster_claims(cluster_id, eid, modality)
        if n:
            out["agreed_clusters"] += 1
            out["agreed_claims"] += n
    log(f"  settle_by_vote {modality}: {out['claims']:,} claims settled on"
        f" {out['clusters']} open clusters; {out['agreed_claims']:,} on"
        f" {out['agreed_clusters']} named clusters where the vote agrees")
    return out


@register("settle_by_vote")
def run(ctx: StageContext) -> None:
    for modality in ("voice", "face"):
        settle(ctx.store, ctx.cfg, modality, log=ctx.log)
