"""The human gate: which clusters to name next, and measuring whether it worked.

Two rules are encoded here rather than left to the operator:

  Rank by extent x content spread. A guest can out-talk a host inside one
  content; only recurring people appear across many.

  Score clusters PER OBSERVATION, never by comparing a cluster centroid to a
  print: an average of thousands of noisy embeddings collapses toward the middle
  of the space and correlates spuriously with any thin print near it.
"""
from collections import defaultdict
import threading
import time

import numpy as np

from . import gallery, locator, strays as strays_mod
from .models import HUMAN, HUMAN_ATYPICAL


class StaleGeneration(ValueError):
    """A verdict judged against a clustering that no longer exists: the cluster id on
    screen may name a different set of turns now.
    """


class NameConflict(ValueError):
    """A verdict would put a second human name on observations that already carry
    one. `names` is who is there (`human_names_on_cluster`); the caller decides.
    Refusing is the default because the unique key on `assertion` does not: a
    different name is simply another row.
    """

    def __init__(self, names: list[dict], cluster_id: int | None = None):
        self.names, self.cluster_id = names, cluster_id
        super().__init__("already named as " + ", ".join(
            f"{n['name']} ({n['observations']:,} observations)" for n in names))



def links(store):
    """A clip's link to its content's own host (`locator.link`), each content read once."""
    uris: dict = {}

    def url(external_id, start):
        if external_id not in uris:
            c = store.find_content_by_external_id(external_id)
            uris[external_id] = c.uri if c else None
        return locator.link(uris[external_id], external_id, float(start))
    return url

def _print_matrix(store, gallery_cfg, modality="voice"):
    return gallery.matrix(store, gallery_cfg, modality)


# How many vectors are scored at once: big enough to be a matmul, small enough
# that the buffer is megabytes.
VOTE_BATCH = 8192


# How many observations of ONE cluster a vote reads. A vote is a STATISTIC (which
# print won and how often), so a sample decides it like the full vote does.
VOTE_SAMPLE = 2000


def guesses(store, gallery_cfg, modality="voice",
            only: set | None = None,
            sample: int | None = VOTE_SAMPLE,
            prints: tuple | None = None) -> dict[int, dict]:
    """{cluster_id: {name, score, share, rivals}} for every clustered voice.

    Returns the RUNNER-UP too: "probably Alex" and "a coin flip between Alex and
    Dan" must look different to the human deciding.

    `sample` caps how many members of each cluster vote; `None` votes everything.

    `share` is the winner's vote fraction, which doubles as cohesion: a mixed
    cluster splits its votes, a known person at an unusual pitch stays lopsided even
    when the SCORE is low.
    """
    # `prints` is the same gallery for every block of one page, so the caller builds
    # it once; built here when not given (the CLI and the stages).
    ids, mat = (prints if prints is not None
                else _print_matrix(store, gallery_cfg, modality))
    if mat.size == 0:
        return {}
    names = store.entity_names()
    # THE VOTE, NOT THE VECTOR: only which print won and with what similarity survive,
    # so holding every vector would cost gigabytes for two numbers. Scored a batch at a
    # time so the matmul stays a matmul.
    won: "defaultdict[int, list[int]]" = defaultdict(list)
    sim: "defaultdict[int, list[float]]" = defaultdict(list)
    buf = None
    buf_ids: list[int] = []

    def _score_batch():
        if not buf_ids:
            return
        sims = buf[:len(buf_ids)] @ mat.T
        best = sims.argmax(axis=1)
        for cid, eid, s in zip(buf_ids, ids[best],
                               sims[np.arange(len(best)), best]):
            won[cid].append(int(eid))
            sim[cid].append(float(s))
        buf_ids.clear()

    # `only` goes to the STORE: decoding is the cost, and filtering afterwards pays
    # all of it.
    for obs, vec in store.iter_observations(modality=modality,
                                            with_embedding=True,
                                            cluster_ids=only,
                                            per_cluster=sample):
        if vec is not None and obs.cluster_id is not None:
            if buf is None:
                # written into, never stacked: stacking a list of arrays holds the batch twice
                buf = np.empty((VOTE_BATCH, len(vec)), dtype=np.float32)
            buf[len(buf_ids)] = vec
            buf_ids.append(obs.cluster_id)
            if len(buf_ids) >= VOTE_BATCH:
                _score_batch()
    _score_batch()
    out = {}
    for cluster_id, winner_ids in won.items():
        winners = np.asarray(winner_ids)
        best_sims = np.asarray(sim[cluster_id], dtype=np.float32)
        votes = np.bincount(winners)
        order = np.argsort(votes)[::-1]
        total = int(votes.sum()) or 1
        ranked = []
        for eid in order[:3]:
            n = int(votes[eid])
            if not n:
                continue
            ranked.append({
                "name": names.get(int(eid), "?"),
                "share": n / total,
                "score": float(np.median(best_sims[winners == eid])),
            })
        if not ranked:
            continue
        out[cluster_id] = {
            "name": ranked[0]["name"],
            "score": ranked[0]["score"],
            "share": ranked[0]["share"],
            "rivals": ranked[1:],
        }
    return out


class _Facts:
    """Where a review surface gets its per-cluster facts: reach (`cluster_stats`),
    how much already carries a name (`cluster_settled`), and the vote (`guesses`).

    The `vote_clusters` stage writes them to `cluster_vote` once per pass; when that
    table has rows this reads them, otherwise the live reads stand in. Which one
    answered is in `source`. `computed_at` is the pass the facts came from.
    """

    def __init__(self, store, cfg, modality: str, sample: int | None = VOTE_SAMPLE):
        self.store, self.cfg, self.modality, self.sample = store, cfg, modality, sample
        rows = store.cluster_votes(modality) if hasattr(store, "cluster_votes") else []
        self.table = {r["cluster_id"]: r for r in rows} or None
        self.source = "table" if self.table else "live"
        self.computed_at = (max((r.get("computed_at") or "" for r in rows), default=None)
                            if rows else None)
        # A cluster the operator finished AFTER the snapshot still reads as open in it:
        # read live from the ledger and left out until the pass catches up.
        self.touched: set = set()
        if self.table is not None and hasattr(store, "clusters_touched_since"):
            try:
                self.touched = store.clusters_touched_since(modality, self.computed_at)
            except Exception:                      # noqa: BLE001
                self.touched = set()
        self._stats: tuple[float, list] | None = None
        self._settled: dict | None = None
        self._proposals: dict | None = None

    def candidates(self, floor: float) -> list[tuple]:
        """(cluster_id, extent, n_content, n_obs), ranked by reach, as
        `cluster_stats(floor)` returns. A cluster whose every turn a person named has
        `extent_s` None here.
        """
        if self.table is not None:
            rows = [(cid, r["extent_s"], r["n_content"], r["n_obs"])
                    for cid, r in self.table.items()
                    if r["extent_s"] is not None and r["extent_s"] >= floor
                    and cid not in self.touched]
            rows.sort(key=lambda r: (-(r[1] * r[2]), r[0]))
            return rows
        if self._stats is None or self._stats[0] != floor:
            self._stats = (floor, list(self.store.cluster_stats(floor, self.modality)))
        return self._stats[1]

    def settled(self) -> dict:
        if self.table is not None:
            return self.table
        if self._settled is None:
            self._settled = self.store.cluster_settled(self.modality)
        return self._settled

    def proposals(self) -> dict:
        if self.table is not None:
            return {cid: (r["proposal_name"], r["proposal_conf"])
                    for cid, r in self.table.items() if r.get("proposal_name")}
        if self._proposals is None:
            self._proposals = self.store.cluster_proposals(self.modality, "cross_modal")
        return self._proposals

    def hints(self, only) -> dict:
        if self.table is not None:
            out = {}
            for cid in only:
                r = self.table.get(cid)
                if r and r.get("vote_name"):
                    out[cid] = {"name": r["vote_name"], "score": r["vote_score"],
                                "share": r["vote_share"], "rivals": r.get("rivals") or []}
            return out
        return guesses(self.store, self.cfg.section("gallery"), self.modality,
                       only=set(only), sample=self.sample)


def state(store, modality: str = "voice") -> dict:
    """Where review stands for one modality: which clustering GENERATION the ids on
    screen belong to, whether a re-clustering is in flight, when the vote snapshot
    was built, and whether that snapshot is FRESH.

    Stale means the clustering moved since the snapshot, so every cluster id in it
    may name different turns: the queue and verdicts are refused until
    `vote_clusters` rewrites it. No snapshot reads live and cannot be stale; a
    snapshot without a stamp against a clustering that has run IS stale.
    """
    # `or {}`: a store without a ledger (a bare fixture) answers None here
    cs = ((store.clustering_state(modality) if hasattr(store, "clustering_state") else None)
          or {"generation": None, "running_since": None})
    gen = cs.get("generation")
    at = store.cluster_votes_at(modality) if hasattr(store, "cluster_votes_at") else None
    snap_gen = (store.cluster_votes_generation(modality)
                if at and hasattr(store, "cluster_votes_generation") else None)
    snapshot = {"computed_at": at, "generation_run_id": snap_gen} if at else None
    fresh, reason = True, None
    if snapshot is not None and gen is not None and snap_gen != gen["run_id"]:
        fresh = False
        if snap_gen is None:
            reason = (f"the {modality} vote snapshot from {at} carries no clustering "
                      f"generation, and the clustering has run since (run {gen['run_id']}, "
                      f"finished {gen['finished_at']}). The queue is closed until "
                      f"vote_clusters rewrites it.")
        else:
            reason = (f"the {modality} clustering finished at {gen['finished_at']} "
                      f"(run {gen['run_id']}) and the vote snapshot from {at} describes "
                      f"the generation before it (run {snap_gen}). Its cluster ids may "
                      f"name different turns now. The queue is closed until vote_clusters "
                      f"rewrites it.")
    return {"modality": modality, "generation": gen,
            "clustering": ({"running_since": cs["running_since"]}
                           if cs.get("running_since") else None),
            "snapshot": snapshot, "fresh": fresh, "reason": reason}


class GroupSpace:
    """Every group centroid of a modality as one matrix.

    A GROUP is one diarizer label in one content, the unit complete linkage decides
    over; its centroid is the row the cluster stage kept (`group_centroid`). With
    them in one matrix, coherence, nearest neighbours and reach are matrix products.

    Cached per (store, modality), rebuilt when the clustering generation moves.
    `stale` flags a table whose generation trails the archive's (a backfill).
    """

    _cache: dict = {}
    _lock = threading.Lock()
    NAMES_TTL_S = 120.0

    def __init__(self, store, modality: str, rows: list[dict], current_gen: int | None):
        self.store, self.modality = store, modality
        self.keys = [(int(r["content_id"]), r["local_label"]) for r in rows]
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.cluster = np.array([int(r["cluster_id"]) for r in rows], dtype=np.int64)
        self.n = np.array([int(r.get("n_vectors") or 0) for r in rows], dtype=np.int64)
        self.secs = np.array([float(r.get("secs") or 0.0) for r in rows], dtype=np.float64)
        M = np.stack([np.asarray(r["vec"], dtype=np.float32) for r in rows])
        self.M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        self.generation = next((r.get("generation_run_id") for r in rows
                                if r.get("generation_run_id") is not None), None)
        self.stale = current_gen is not None and self.generation != current_gen
        self._names: tuple[float, dict] | None = None
        self._clusters: tuple | None = None
        self._field: dict | None = None

    @classmethod
    def get(cls, store, modality: str = "voice") -> "GroupSpace | None":
        if not hasattr(store, "group_centroids"):
            return None
        cur = None
        if hasattr(store, "clustering_state"):
            g = (store.clustering_state(modality) or {}).get("generation")
            cur = g["run_id"] if g else None
        key = (id(store), modality)
        hit = cls._cache.get(key)
        if hit is not None and hit.generation == cur and cur is not None:
            return hit
        with cls._lock:
            hit = cls._cache.get(key)
            if hit is not None and hit.generation == cur and cur is not None:
                return hit
            rows = store.group_centroids(modality)
            if not rows:
                return None
            space = cls(store, modality, rows, cur)
            cls._cache[key] = space
            return space

    def groups_of(self, cluster_id: int) -> np.ndarray:
        return np.where(self.cluster == int(cluster_id))[0]

    def agreement(self, cluster_id: int) -> dict:
        """{(content_id, local_label): how much this group agrees with THE REST of its own
        cluster}.

        The single definition: the cluster card and the queue both need it, and the "not
        this one" control renders only where an agreement exists. One small matmul, so a
        page can afford it. {} for a one-group cluster: undefined, not zero.
        """
        idx = self.groups_of(cluster_id)
        if len(idx) < 2:
            return {}
        G = self.M[idx]
        S = G @ G.T
        # the diagonal is this group with itself and is not agreement
        np.fill_diagonal(S, 0.0)
        means = S.sum(axis=1) / (len(idx) - 1)
        return {self.keys[i]: round(float(m), 3) for i, m in zip(idx, means)}

    def centroid_of(self, idx: np.ndarray) -> np.ndarray | None:
        if len(idx) == 0:
            return None
        w = np.maximum(self.n[idx], 1).astype(np.float32)[:, None]
        v = (self.M[idx] * w).sum(axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    def names(self) -> dict:
        """{(content_id, label): name} a person gave, briefly cached."""
        now = time.monotonic()
        if self._names and now - self._names[0] < self.NAMES_TTL_S:
            return self._names[1]
        got = self.store.group_names(self.modality) if hasattr(self.store, "group_names") else {}
        self._names = (now, got)
        return got

    def clusters(self):
        """(cluster ids, one centroid per cluster, seconds per cluster), lazily, for
        `reach`.
        """
        if self._clusters is None:
            ids = np.unique(self.cluster)
            C = np.zeros((len(ids), self.M.shape[1]), dtype=np.float32)
            secs = np.zeros(len(ids))
            for i, c in enumerate(ids):
                idx = np.where(self.cluster == c)[0]
                C[i] = self.centroid_of(idx)
                secs[i] = self.secs[idx].sum()
            self._clusters = (ids, C, secs)
        return self._clusters

    # pairs sampled to describe the field
    FIELD_PAIRS = 200_000

    def field(self, bar: "float | None" = None) -> dict:
        """What a similarity MEANS in this archive: percentiles of pairs from different
        clusters and from the same cluster, from a sample, once per generation.

        `bar` is the MODALITY'S `min_assign`. Cached per bar: a number computed at one
        threshold must never be served for another.
        """
        bar = float(_bars({}, self.modality)[0] if bar is None else bar)
        if self._field is not None and self._field.get("bar") == bar:
            return self._field
        rng = np.random.default_rng(0)
        n = len(self.keys)
        out: dict = {"groups": n, "bar": bar}
        if n >= 4:
            a = rng.integers(0, n, self.FIELD_PAIRS)
            b = rng.integers(0, n, self.FIELD_PAIRS)
            keep = (a != b) & (self.cluster[a] != self.cluster[b])
            if keep.any():
                d = (self.M[a[keep]] * self.M[b[keep]]).sum(1)
                out["different"] = {f"p{q}": round(float(np.percentile(d, q)), 3)
                                    for q in (50, 95, 99)}
                out["different"]["above_min_assign"] = round(float((d >= bar).mean()), 4)
        same = []
        for c in np.unique(self.cluster):
            idx = np.where(self.cluster == c)[0]
            if 2 <= len(idx) <= 40:
                G = self.M[idx]
                S = G @ G.T
                same.append(S[np.triu_indices(len(idx), 1)])
        if same:
            sm = np.concatenate(same)
            out["same"] = {f"p{q}": round(float(np.percentile(sm, q)), 3) for q in (5, 25, 50)}
            out["same"]["pairs"] = int(len(sm))
        self._field = out
        return out

    def percentile_of_field(self, v: float | None) -> float | None:
        """Where a similarity sits among pairs from DIFFERENT clusters: how unusual it is
        for two unrelated voices to score this.
        """
        f = self.field().get("different")
        if v is None or not f:
            return None
        for q in (99, 95, 50):
            if v >= f[f"p{q}"]:
                return float(q)
        return None

    def meta(self, idx) -> dict:
        ids = {int(self.keys[i][0]) for i in idx}
        return self.store.contents_by_id(ids) if hasattr(self.store, "contents_by_id") else {}


def _group_row(space, i: int, sim: float | None, own_cluster: int | None, meta: dict, names: dict) -> dict:
    cid, lab = space.keys[i]
    m = meta.get(cid, {})
    return {"content_id": cid, "local_label": lab, "cluster_id": int(space.cluster[i]),
            "external_id": m.get("external_id"), "title": m.get("title"),
            "date": (m.get("published_at") or "")[:10] or None,
            "n_vectors": int(space.n[i]), "secs": round(float(space.secs[i]), 1),
            "sim": (round(float(sim), 3) if sim is not None else None),
            "own": (own_cluster is not None and int(space.cluster[i]) == int(own_cluster)),
            "named": names.get((cid, lab))}


def _bars(section, modality: str) -> "tuple[float, float]":
    """(min_assign, confident_above) for a modality, with the defaults that modality
    actually runs at. A shared default would quote the voice bars for faces.
    """
    if modality == "voice":
        return (float(section.get("min_assign", 0.55)),
                float(section.get("confident_above", 0.65)))
    return (float(section.get("min_assign", 0.50)),
            float(section.get("confident_above", 0.50)))


def coherence(store, cfg, cluster_id: int, modality: str = "voice", k: int = 5,
              space: "GroupSpace | None" = None) -> dict | None:
    """Is this cluster one person? Three tests with their controls: the groups against
    each other and the minimum (linkage guarantees 0.600); the same-call ceiling,
    from an interleaved split of each group's own vectors; and each group's nearest
    neighbours ANYWHERE: if a stranger outranks its own cluster's groups, the cluster
    is CROWDED.
    """
    space = space or GroupSpace.get(store, modality)
    if space is None:
        return None
    idx = space.groups_of(cluster_id)
    if len(idx) == 0:
        return None
    G = space.M[idx]
    S = G @ G.T
    agreement = space.agreement(cluster_id)
    meta = space.meta(idx)
    names = space.names()
    pairs, internal_min = [], None
    if len(idx) > 1:
        iu = np.triu_indices(len(idx), 1)
        internal_min = float(S[iu].min())
        pairs = [{"a": _group_row(space, idx[i], None, cluster_id, meta, names),
                  "b": _group_row(space, idx[j], None, cluster_id, meta, names),
                  "sim": round(float(S[i, j]), 3)} for i, j in zip(*iu)]
    # nearest anywhere, per group
    sims_all = G @ space.M.T
    per_group, worst_stranger = [], None
    all_meta_idx = set()
    ranks = []
    for gi, i in enumerate(idx):
        order = np.argsort(-sims_all[gi])
        order = order[order != i]
        top = order[:k]
        all_meta_idx.update(int(j) for j in top)
        own_positions = [p for p, j in enumerate(order, 1) if space.cluster[j] == cluster_id]
        own_rank = own_positions[0] if own_positions else None
        stranger = next((float(sims_all[gi][j]) for j in order if space.cluster[j] != cluster_id), None)
        if stranger is not None:
            worst_stranger = stranger if worst_stranger is None else max(worst_stranger, stranger)
        ranks.append((i, top, own_rank, stranger))
    meta.update(space.meta(np.array(sorted(all_meta_idx), dtype=np.int64)) if all_meta_idx else {})
    # the same-call ceiling
    halves: dict = {}
    if hasattr(store, "cluster_vectors"):
        by_group: dict = defaultdict(list)
        for cid, lab, vec in store.cluster_vectors(cluster_id, modality):
            if vec is not None:
                by_group[(cid, lab)].append(vec / (np.linalg.norm(vec) + 1e-9))
        for key, vs in by_group.items():
            if len(vs) >= 8:
                a = np.mean(np.stack(vs[0::2]), 0); b = np.mean(np.stack(vs[1::2]), 0)
                halves[key] = round(float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9)), 3)
    for gi, (i, top, own_rank, stranger) in enumerate(ranks):
        # how much THIS group agrees with the rest of its own cluster
        agree = agreement.get(space.keys[i])
        per_group.append({
            "group": _group_row(space, i, None, cluster_id, meta, names),
            "agreement": agree,
            "split_half": halves.get(space.keys[i]),
            "nearest": [_group_row(space, int(j), float(sims_all[list(idx).index(i)][j]), cluster_id, meta, names)
                        for j in top],
            "own_rank": own_rank,
            "nearest_stranger": (round(stranger, 3) if stranger is not None else None),
        })
    crowded = (internal_min is not None and worst_stranger is not None and worst_stranger > internal_min)
    # The field is the control that makes the numbers above readable.
    fld = space.field(_bars(cfg.section("attribute" if modality == "voice"
                                       else "identify_faces"), modality)[0])
    weak = (internal_min is not None and "same" in fld and internal_min < fld["same"]["p5"])
    # The group that agrees least with the rest, judged against ITS OWN CLUSTER, not
    # the archive: "stands out from its own" is the question.
    agrees = [g for g in per_group if g["agreement"] is not None]
    odd = min(agrees, key=lambda g: g["agreement"], default=None)
    rest = sorted(g["agreement"] for g in agrees if g is not odd)
    odd_stands_out = bool(
        odd is not None and len(agrees) > 2 and rest
        and odd["agreement"] < 0.9 * float(np.median(rest)))
    return {"groups": len(idx), "internal_min": (round(internal_min, 3) if internal_min is not None else None),
            "floor": 0.600, "pairs": pairs, "per_group": per_group,
            "nearest_stranger": (round(worst_stranger, 3) if worst_stranger is not None else None),
            "crowded": crowded, "field": fld, "weak": weak,
            "odd_one_out": ({"content_id": odd["group"]["content_id"],
                             "local_label": odd["group"]["local_label"],
                             "agreement": odd["agreement"]} if odd_stands_out else None),
            "stranger_percentile": space.percentile_of_field(worst_stranger),
            "generation": space.generation, "stale": space.stale}


def neighbourhood(store, cfg, cluster_id: int, modality: str = "voice", k: int = 8,
                  space: "GroupSpace | None" = None) -> dict | None:
    """The nearest groups anywhere to this cluster's centroid, own marked, named
    marked, with how many sit above the two bars attribution uses.
    """
    space = space or GroupSpace.get(store, modality)
    if space is None:
        return None
    idx = space.groups_of(cluster_id)
    c = space.centroid_of(idx)
    if c is None:
        return None
    sims = space.M @ c
    order = np.argsort(-sims)
    order = order[~np.isin(order, idx)]
    # The MODALITY'S own bars: quoting a higher bar than the one that claims
    # understates the blast radius.
    a = cfg.section("attribute" if modality == "voice" else "identify_faces")
    lo, hi = _bars(a, modality)
    top = order[:k]
    meta = space.meta(top); names = space.names()
    fld = space.field(lo)
    above = int((sims[order] >= lo).sum())
    # what share of the archive that is, against what the field says is normal
    expected = fld.get("different", {}).get("above_min_assign")
    return {"nearest": [_group_row(space, int(j), float(sims[j]), cluster_id, meta, names) for j in top],
            "groups_above_min_assign": above,
            "groups_above_confident": int((sims[order] >= hi).sum()),
            "groups": len(order),
            "share_above_min_assign": round(above / max(1, len(order)), 4),
            "field_share_above_min_assign": expected,
            "bars": {"min_assign": lo, "confident_above": hi}}


def reach(store, cfg, cluster_id: int, modality: str = "voice", k: int = 12,
          space: "GroupSpace | None" = None) -> dict | None:
    """What a print built from this cluster would CLAIM: the other clusters its
    centroid scores at or above `min_assign` and, separately, `confident_above`, in
    clusters and hours at BOTH (the confident column alone is not the blast radius).
    The centroid is a proxy for the per-era print.
    """
    space = space or GroupSpace.get(store, modality)
    if space is None:
        return None
    idx = space.groups_of(cluster_id)
    c = space.centroid_of(idx)
    if c is None:
        return None
    ids, C, secs = space.clusters()
    sims = C @ c
    # The MODALITY'S own bars: quoting a higher bar than the one that claims
    # understates the blast radius.
    a = cfg.section("attribute" if modality == "voice" else "identify_faces")
    lo, hi = _bars(a, modality)
    others = ids != int(cluster_id)
    at_lo, at_hi = others & (sims >= lo), others & (sims >= hi)
    order = np.argsort(-sims)
    order = [i for i in order if others[i] and sims[i] >= lo][:k]
    names = space.names()
    named_of = {}
    for i in order:
        for gi in np.where(space.cluster == ids[i])[0]:
            nm = names.get(space.keys[gi])
            if nm:
                named_of[int(ids[i])] = nm
                break
    return {"proxy": "cluster centroid against every other cluster's",
            "at_min_assign": {"bar": lo, "clusters": int(at_lo.sum()), "hours": round(float(secs[at_lo].sum()) / 3600, 2)},
            "at_confident": {"bar": hi, "clusters": int(at_hi.sum()), "hours": round(float(secs[at_hi].sum()) / 3600, 2)},
            "top": [{"cluster_id": int(ids[i]), "sim": round(float(sims[i]), 3),
                     "secs": round(float(secs[i]), 0), "named": named_of.get(int(ids[i]))} for i in order]}


def _resolve_side(space, store, spec: str) -> dict | None:
    """One side of a comparison, from a string a link can carry: `cluster:422`,
    `group:1238/SPEAKER_19`, or `person:(Caller) Fabiola`.
    """
    kind, _, rest = spec.partition(":")
    if kind == "cluster" and rest.strip().lstrip("-").isdigit():
        idx = space.groups_of(int(rest))
        if len(idx) == 0:
            return None
        return {"kind": "cluster", "id": int(rest), "label": f"cluster {int(rest)}",
                "idx": idx, "vec": space.centroid_of(idx),
                "groups": len(idx), "secs": round(float(space.secs[idx].sum()), 1)}
    if kind == "group":
        cid, _, lab = rest.partition("/")
        key = (int(cid), lab) if cid.strip().isdigit() else None
        i = space.index.get(key) if key else None
        if i is None:
            return None
        meta = space.meta([i]).get(int(cid), {})
        return {"kind": "group", "id": rest, "idx": np.array([i]),
                "label": f"{(meta.get('published_at') or '')[:10]} {meta.get('external_id') or cid} {lab}",
                "vec": space.M[i], "groups": 1, "secs": round(float(space.secs[i]), 1)}
    if kind == "person":
        # a person is their labelled groups: the same unit, selected by name
        names = space.names()
        want = rest.strip().lower()
        idx = np.array([i for i, k in enumerate(space.keys)
                        if (names.get(k) or "").lower() == want], dtype=np.int64)
        if len(idx) == 0:
            return None
        return {"kind": "person", "id": rest, "label": rest, "idx": idx,
                "vec": space.centroid_of(idx), "groups": len(idx),
                "secs": round(float(space.secs[idx].sum()), 1)}
    return None


def compare(store, cfg, a: str, b: str, modality: str = "voice", k: int = 6) -> dict | None:
    """Are these two the same voice? The number alone decides nothing, so this answers
    with the field it sits in: what A's own other groups score against it, whether
    complete linkage would merge the pair, and where B ranks among every group for A.
    """
    space = GroupSpace.get(store, modality)
    if space is None:
        return None
    A, B = _resolve_side(space, store, a), _resolve_side(space, store, b)
    if A is None or B is None:
        return {"error": f"nothing here called {a if A is None else b!r}",
                "a": a, "b": b, "modality": modality}
    sim = float(A["vec"] @ B["vec"])
    # A's own: the other groups of whatever A is, which is the control
    own = [i for i in A["idx"]]
    own_sims = [float(space.M[i] @ space.M[j]) for i in own for j in own if i < j]
    own_best = max(own_sims) if own_sims else None
    own_worst = min(own_sims) if own_sims else None
    # every pair between the two sides, because complete linkage needs the worst
    cross = space.M[A["idx"]] @ space.M[B["idx"]].T
    cross_min, cross_max = float(cross.min()), float(cross.max())
    floor = 1.0 - float(cfg.section("cluster").get(f"distance_{modality}",
                                                   cfg.section("cluster").get("distance", 0.40)))
    # where B ranks for A, over the whole archive
    sims = space.M @ A["vec"]
    order = np.argsort(-sims)
    order = order[~np.isin(order, A["idx"])]
    rank = next((p for p, j in enumerate(order, 1) if j in set(B["idx"].tolist())), None)
    meta = space.meta(order[:k]); names = space.names()
    fld = space.field(_bars(cfg.section("attribute" if modality == "voice"
                                       else "identify_faces"), modality)[0])
    same = fld.get("same") or {}
    # TWO facts, not one word: both are true of a missed merge and of a confusion, and
    # the operator must see which they are looking at.
    outranks_own = own_best is not None and sim > own_best
    verdict = ("same" if sim >= same.get("p50", 0.78)
               else "outranks_own" if outranks_own
               else "would_merge" if cross_min >= floor
               else "apart")
    return {
        "modality": modality, "a": {k2: A[k2] for k2 in ("kind", "id", "label", "groups", "secs")},
        "b": {k2: B[k2] for k2 in ("kind", "id", "label", "groups", "secs")},
        "sim": round(sim, 3),
        "pairs": {"min": round(cross_min, 3), "max": round(cross_max, 3),
                  "floor": round(floor, 3), "would_merge": cross_min >= floor},
        "a_own": {"best": (round(own_best, 3) if own_best is not None else None),
                  "worst": (round(own_worst, 3) if own_worst is not None else None),
                  "groups": len(own)},
        "rank_of_b": rank, "groups": len(space.keys),
        "field": fld, "verdict": verdict, "outranks_own": outranks_own,
        "nearest": [_group_row(space, int(j), float(sims[j]), None, meta, names)
                    for j in order[:k]],
    }


def consequence(store, cfg, cluster_id: int, modality: str, name: str, learn: bool = True,
                type: str | None = None, content_id: int | None = None,
                exclude_groups: "list | None" = None) -> dict:
    """What pressing the verdict button would do, before it is pressed: the reach of
    the LABEL, who already named these turns, the share of the person's print these
    vectors would be per era, and the reach of the PRINT the label arms (or that it
    never competes, for a kind the gallery excludes).
    """
    facts = _Facts(store, cfg, modality)
    st = {r[0]: r for r in facts.candidates(0)}.get(cluster_id)
    was = facts.settled().get(cluster_id) or {}
    total_s = float(was.get("total_s") or (st[1] if st else 0.0) or 0.0)
    out: dict = {"cluster_id": cluster_id, "modality": modality, "name": name,
                 "label": {"turns_unnamed": int(st[3]) if st else 0, "works": int(st[2]) if st else 0,
                           "hours": round(total_s / 3600, 2), "named_share": round(float(was.get("settled_s") or 0) / total_s, 3) if total_s else 0.0,
                           "content_id": content_id}}
    # The same scope the verdict will take, exclusions included.
    out["conflicts"] = conflicts(store, cluster_id, name, modality, content_id,
                                 exclude_groups=exclude_groups)
    out["excluded_groups"] = [list(g) for g in (exclude_groups or [])]
    # the person as they stand
    by_name = {v.lower(): k for k, v in store.entity_names().items()} if hasattr(store, "entity_names") else {}
    eid = by_name.get(name.strip().lower())
    ent = next((e for e in store.get_entities() if e.id == eid), None) if eid is not None and hasattr(store, "get_entities") else None
    kind = type or (ent.type if ent is not None else "person")
    excluded_kinds = set(cfg.section("gallery").get("exclude_types") or ())
    out["person"] = {"exists": eid is not None, "entity_id": eid, "type": kind,
                     "gallery_override": (ent.gallery_override if ent is not None else None)}
    space = GroupSpace.get(store, modality)
    # the print
    if not learn:
        out["print"] = {"teaches": False, "competes": False,
                        "why": "recorded as human_atypical: counts as their time, teaches no print"}
    else:
        competes = kind not in excluded_kinds and not (ent is not None and ent.gallery_override is False)
        pr: dict = {"teaches": True, "competes": competes,
                    "why": (None if competes else
                            (f"{kind}s never enter the gallery" if kind in excluded_kinds
                             else "this person is forced out of the gallery"))}
        # share per era
        if space is not None:
            idx = space.groups_of(cluster_id)
            meta = space.meta(idx)
            era_years = int(cfg.section("cluster").get("era_years", 3) or 3)
            adds: dict = defaultdict(float)
            for i in idx:
                y = (meta.get(space.keys[i][0], {}).get("published_at") or "")[:4]
                if y.isdigit():
                    adds[int(y) // era_years * era_years] += float(space.secs[i])
            has: dict = defaultdict(float)
            if eid is not None and hasattr(store, "labelled_seconds_by_year"):
                for y, secs in store.labelled_seconds_by_year(eid, modality).items():
                    if str(y).isdigit():
                        has[int(y) // era_years * era_years] += float(secs)
            pr["share"] = [{"era": f"{e}-{e + era_years - 1}", "adds_s": round(a, 0), "has_s": round(has.get(e, 0.0), 0),
                            "share": (round(a / (has[e] + a), 4) if (has.get(e, 0.0) + a) > 0 else None),
                            "new_print": has.get(e, 0.0) <= 0}
                           for e, a in sorted(adds.items())]
            pr["reach"] = reach(store, cfg, cluster_id, modality, space=space)
            co = coherence(store, cfg, cluster_id, modality, k=1, space=space)
            pr["crowded"] = bool(co and co.get("crowded"))
            pr["nearest_stranger"] = co.get("nearest_stranger") if co else None
            pr["internal_min"] = co.get("internal_min") if co else None
        out["print"] = pr
    return out


def compute_rollup(store, cfg, modality: str, sample: int | None = 200) -> list[dict]:
    """The facts for every cluster of the modality, from the live reads: what
    `vote_clusters` writes to `cluster_vote`. `extent_s` is None for a cluster only
    `cluster_settled` knows (every turn named by a person). `sample` is per cluster.
    """
    live = _Facts(store, cfg, modality, sample=sample)
    live.table, live.source = None, "live"
    stats = {r[0]: r for r in live.candidates(0)}
    settled = live.settled()
    proposals = live.proposals()
    ids = set(stats) | set(settled)
    hints = live.hints(ids) if ids else {}
    rows = []
    for cid in sorted(ids):
        st = stats.get(cid)
        was = settled.get(cid) or {}
        h = hints.get(cid) or {}
        prop = proposals.get(cid)
        rows.append({
            "cluster_id": cid,
            "extent_s": float(st[1]) if st else None,
            "n_content": int(st[2]) if st else 0,
            "n_obs": int(st[3]) if st else 0,
            "total_s": float(was.get("total_s") or 0.0),
            "settled_s": float(was.get("settled_s") or 0.0),
            "people": int(was.get("people") or 0),
            "top_name": was.get("top_name"),
            "top_share": float(was.get("top_share") or 0.0),
            "top_secs": float(was.get("top_secs") or 0.0),
            "spread_share": float(was.get("spread_share") or 0.0),
            "vote_name": h.get("name"),
            "vote_score": (float(h["score"]) if h.get("score") is not None else None),
            "vote_share": (float(h["share"]) if h.get("share") is not None else None),
            "rivals": h.get("rivals") or [],
            "proposal_name": prop[0] if prop else None,
            "proposal_conf": (float(prop[1]) if prop and prop[1] is not None else None),
        })
    return rows


def queue(store, cfg, top: int = 20, clips: int | None = None,
          modality: str = "voice") -> list[dict]:
    """Unlabelled clusters worth a human's attention, most valuable first.

    A cluster is retired when its speech ALREADY CARRIES a settled name, not when a
    print merely resembles it: `attribute` decides per segment and often lands lower.
    The print score stays as a HINT ("is this Alex?" is cheaper than "who is
    this?").

    Modality-scoped throughout: cluster ids are per modality and collide.
    """
    url = links(store)
    n_clips = clips_for(cfg, clips)
    bar = cfg.section("attribute")["confident_above"]
    # How much of a cluster must be named before nothing is left worth asking. Not
    # 1.0: the tail of any cluster is sub-second fragments.
    settled_bar = float(cfg.section("review").get("settled_above", 0.9))
    # candidates first, hints second: guesses decode a vector per clustered observation
    dismissed = store.dismissed_clusters(modality)
    # Clusters two DIFFERENT people named BY HAND: the strongest mixture signal. One
    # grouped read for the page.
    rival = (store.clusters_with_rival_human_names(modality)
             if hasattr(store, "clusters_with_rival_human_names") else set())
    floor = (cfg.section("cluster").get("min_cluster_s", 60)
             if modality == "voice" else 0)
    facts = _Facts(store, cfg, modality)
    candidates = [row for row in facts.candidates(floor)
                  if row[0] not in dismissed]
    # ONCE for the page. None until the cluster stage has written centroids, and every
    # sample then carries `agreement: None`.
    space = GroupSpace.get(store, modality)
    # Fall back to another modality's cross-modal proposal: a face cluster has no
    # faceprint to match until someone names one.
    proposals = facts.proposals()
    # Also once, not per block: the scan for settled names costs the same for one block
    # as for the whole workspace.
    settled = facts.settled()
    block_size = max(top * 4, 40)
    rows = []
    for start in range(0, len(candidates), block_size):
        if len(rows) >= top:
            break
        block = candidates[start:start + block_size]
        hints = facts.hints({r[0] for r in block})
        for cluster_id, extent, n_content, n_obs in block:
            if len(rows) == top:
                # cluster_stats is already ranked, so stopping here keeps the top rows
                break
            hint = hints.get(cluster_id)
            name = hint["name"] if hint else "?"
            score = hint["score"] if hint else 0.0
            share = hint["share"] if hint else 0.0
            rivals = hint["rivals"] if hint else []
            # THE OUTCOME, not the prediction: `settled` is from assertions that exist, `score`
            # is a guess about what attribution would do.
            was = settled.get(cluster_id) or {}
            total_s = was.get("total_s") or 0.0
            named_share = ((was.get("settled_s") or 0.0) / total_s) if total_s else 0.0
            # A dominant name covering a sliver of the cluster is not a fact about it.
            top_of_cluster = ((was.get("top_secs") or 0.0) / total_s
                              if total_s else 0.0)
            mostly = (was.get("top_name")
                      if top_of_cluster >= MIN_GUESS_BASIS else None)
            if named_share >= settled_bar:
                continue          # its speech already has names; nothing to ask
            # A cross-modal proposal is confident and still unconfirmed, and only a human
            # confirmation turns it into training data. Tested against a bar it would vanish
            # from the queue and the loop could never close.
            proposed = False
            if name == "?" and cluster_id in proposals:
                name, score = proposals[cluster_id]
                proposed = True
            mixed = is_mixed(was, human_names=2 if cluster_id in rival else 0)
            rows.append({
                "cluster_id": cluster_id,
                "hours": extent / 3600,
                "content_count": n_content,
                "observations": n_obs,
                "closest_known": name,
                "similarity": score,
                "share": share,
                "rivals": rivals,
                "proposed": proposed,
                # Decided here so the queue and the cluster card cannot phrase the same vote
                # two ways.
                "guess": standing({"name": name, "score": score,
                                   "share": share, "rivals": rivals},
                                  cfg, modality),
                # `top_share` (dominance), not a COUNT of names: the count measures attribution
                # noise. Low dominance is the real "several people" signal.
                "named_share": round(named_share, 3),
                "people": was.get("people") or 0,
                "named_mostly": mostly,
                "top_share": round(was.get("top_share") or 0.0, 3),
                "top_of_cluster": round(top_of_cluster, 4),
                # decided HERE so both review surfaces agree
                "mixed": mixed,
                # Every sample carries its GROUP and agreement on the queue row itself: the "not
                # this one" control renders only where an agreement exists.
                "samples": with_agreement(attach_here(store, cluster_id, [
                    {**s, "url": url(s["external_id"], s["start_pos"])}
                    for s in store.cluster_samples(cluster_id, n_clips, modality)],
                    modality), space, cluster_id),
                # EVIDENCE PER SIDE for a contested cluster: sampling the whole cluster can hand a
                # reviewer two clips from the same side and make a mixture look clean.
                "sides": [
                    {**side, "samples": [
                        {**s, "url": url(s["external_id"], s["start_pos"])}
                        for s in side["samples"]]}
                    for side in (store.cluster_sides(
                        cluster_id, modality, sides=2,
                        per_side=max(2, n_clips // 2))
                        if mixed else [])],
            })
    return rows


# How much of a cluster the commonest name must cover before it is offered as a
# guess. A BASIS threshold, not a confidence one: `top_share` reads 100% off a
# single named turn.
MIN_GUESS_BASIS = 0.05

# Below this dominance, a cluster is flagged as possibly more than one person.
# Machine noise routinely sits at 80 to 95%, so the flag is set at the tail.
MIXED_BELOW = 0.6


def is_mixed(was: dict, human_names: int = 0) -> bool:
    """Does this cluster hold two people?

    Two humans naming different people inside one cluster settles it, whatever the
    share. Otherwise measured over EVERY claim, not only the settled ones: on an open
    cluster the settled part is tiny and only says how much the machine agrees with
    itself. Falls back to the settled share when no spread was computed.
    """
    if int(human_names or 0) > 1:
        return True
    spread = float(was.get("spread_share") or 0.0)
    if spread > 0:
        return spread < MIXED_BELOW
    return bool(was.get("top_name")) and float(was.get("top_share") or 0.0) < MIXED_BELOW


def _split_clusters(store, cfg, modality, facts: "_Facts | None" = None):
    """(open, retired): the clusters a human could still be asked about, and the ones
    already settled by name, each with the `cluster_settled` row that retired it.
    Above the extent floor and not dismissed in both cases.
    """
    settled_bar = float(cfg.section("review").get("settled_above", 0.9))
    dismissed = store.dismissed_clusters(modality)
    floor = (cfg.section("cluster").get("min_cluster_s", 60)
             if modality == "voice" else 0)
    facts = facts or _Facts(store, cfg, modality)
    settled = facts.settled()
    open_rows, retired = [], {}
    for row in facts.candidates(floor):
        if row[0] in dismissed:
            continue
        was = settled.get(row[0]) or {}
        total_s = was.get("total_s") or 0.0
        if total_s and (was.get("settled_s") or 0.0) / total_s >= settled_bar:
            retired[row[0]] = was
            continue
        open_rows.append(row)
    return open_rows, retired


def _open_clusters(store, cfg, modality, facts: "_Facts | None" = None):
    """The clusters a human could still be asked about: above the extent floor, not
    dismissed, and not already settled by name.
    """
    return _split_clusters(store, cfg, modality, facts)[0]


# Words below which a transcript identifies nothing ("So", "is").
USABLE_WORDS = 3

# Candidates shortlisted per sample wanted, before preferring ones with words;
# small so the transcript read after the pick stays bounded.
SHORTLIST = 3

# Samples shown per cluster: as many clips as fit on screen without scrolling past
# the verdict buttons.
DEFAULT_CLIPS = 6


def clips_for(cfg, given: int | None = None) -> int:
    if given is not None:
        return max(1, int(given))
    return max(1, int(cfg.section("review").get("clips", DEFAULT_CLIPS)))


def rank_samples(rows: list[dict], n: int) -> list[dict]:
    """The `n` most useful of a shortlist: transcribed turns first, longest first
    within each group.

    Thin turns are kept rather than dropped, because a cluster can be made entirely
    of them. Pure; both adapters call it so they rank evidence the same way.
    """
    def usable(r) -> bool:
        return len((r.get("words") or "").split()) >= USABLE_WORDS

    ranked = sorted(rows, key=lambda r: (not usable(r),
                                         -float(r.get("duration") or 0)))
    return ranked[:n]


def with_agreement(samples: list[dict], space, cluster_id: int) -> list[dict]:
    """Stamp each sample with how much its group agrees with the rest.

    `None` rather than absent where the space cannot say: absent and 0.0 are what it
    must never be confused with.
    """
    agree = space.agreement(cluster_id) if space is not None else {}
    return [{**s, "agreement": agree.get((s.get("content_id"), s.get("local_label")))}
            for s in samples]


def attach_here(store, cluster_id: int, samples: list[dict],
                modality: str = "voice") -> list[dict]:
    """Give every sample the reach of a label scoped to ITS episode (`here`), so the
    card can offer "them, here" beside "them, everywhere". One count per distinct
    episode among the samples.
    """
    reach: dict[int, dict] = {}
    out = []
    for s in samples:
        cid = s.get("content_id")
        if cid is not None and cid not in reach:
            reach[cid] = store.cluster_reach_in(cluster_id, cid, modality)
        out.append({**s, "here": reach.get(cid)})
    return out


def one_cluster(store, cfg, cluster_id: int, modality: str = "voice") -> dict | None:
    """One cluster, for the Inspector: what it is, how much, who it is said to be, how
    the prints vote, both sides if contested, and any verdict given.

    Composed from the queue's reads so the panel cannot disagree with the queue.
    None when nothing in this modality carries the id (a renumbered link).
    """
    facts = _Facts(store, cfg, modality)
    if facts.source == "table":
        was = facts.settled().get(cluster_id)
        stats = {r[0]: r for r in facts.candidates(0)}.get(cluster_id)
    else:
        was = (store.cluster_settled(modality, only={cluster_id}) or {}).get(cluster_id)
        stats = {r[0]: r for r in store.cluster_stats(modality=modality)}.get(cluster_id)
    if was is None and stats is None:
        return None
    total_s = float((was or {}).get("total_s") or (stats[1] if stats else 0.0) or 0.0)
    settled_s = float((was or {}).get("settled_s") or 0.0)
    named_share = settled_s / total_s if total_s else 0.0
    top_secs = float((was or {}).get("top_secs") or 0.0)
    top_of_cluster = top_secs / total_s if total_s else 0.0
    mostly = (was or {}).get("top_name") if top_of_cluster >= MIN_GUESS_BASIS else None
    top_share = float((was or {}).get("top_share") or 0.0)
    # the card asks about ONE cluster, so the direct read is the cheaper one
    _rivals = (store.human_names_on_cluster(cluster_id, modality)
               if hasattr(store, "human_names_on_cluster") else [])
    mixed = is_mixed(was or {},
                     human_names=len({r.get("entity_id") for r in _rivals}))

    hint = facts.hints({cluster_id}).get(cluster_id)
    verdict = next((v for v in ("split", "unnameable", "suppressed", "settled_by_vote")
                    if cluster_id in store.cluster_verdicts(modality, v)), None)
    # None until the cluster stage has written its centroids once
    space = GroupSpace.get(store, modality)
    co_view = coherence(store, cfg, cluster_id, modality, space=space) if space else None
    agree_of = {(g["group"]["content_id"], g["group"]["local_label"]): g["agreement"]
                for g in (co_view or {}).get("per_group", [])}
    views = {"coherence": co_view,
             "neighbourhood": neighbourhood(store, cfg, cluster_id, modality, space=space) if space else None,
             "reach": reach(store, cfg, cluster_id, modality, space=space) if space else None}
    n_clips = clips_for(cfg)
    link = links(store)
    url = lambda x: {**x, "url": link(x["external_id"], x["start_pos"])}  # noqa: E731
    return {
        "cluster_id": cluster_id, "modality": modality,
        "hours": round(total_s / 3600, 2),
        "works": stats[2] if stats else None,
        "turns": stats[3] if stats else None,
        "named_share": round(named_share, 4), "named_mostly": mostly,
        "top_share": round(top_share, 4), "mixed": mixed,
        "vote": ({"name": hint["name"], "score": round(float(hint["score"]), 3),
                  "share": round(float(hint["share"]), 3),
                  "rivals": hint.get("rivals", [])} if hint else None),
        "guess": standing(hint, cfg, modality),
        "verdict": verdict,
        **views,
        # a sample from the odd group out is one a reviewer should not judge the cluster by
        "samples": [{**url(x), "agreement": agree_of.get((x.get("content_id"), x.get("local_label")))}
                    for x in store.cluster_samples(cluster_id, n_clips, modality)],
        "small_groups": small_groups(store, space, cluster_id, modality),
        "stray_bits": (None if not hasattr(store, "cluster_turns")
                       else {"skipped": f"over {STRAY_BITS_MAX_TURNS:,} turns", "count": 0, "seconds": 0.0,
                             "bits": [], "all": []}
                       if stats and int(stats[3] or 0) > STRAY_BITS_MAX_TURNS
                       else stray_bits(store, cfg, cluster_id, modality)),
        "sides": ([{**side, "samples": [url(x) for x in side["samples"]]}
                   for side in store.cluster_sides(cluster_id, modality, sides=2,
                                                   per_side=max(2, n_clips // 2))]
                  if mixed else []),
    }


# A group this small is where a cluster's strays hide. The samples a reviewer hears
# are the longest, clearest turns, so without this they never hear the rest.
SMALL_GROUP_S = 15.0
SMALL_GROUPS_SHOWN = 6


def small_groups(store, space, cluster_id: int, modality: str = "voice",
                 below_s: float = SMALL_GROUP_S, shown: int = SMALL_GROUPS_SHOWN) -> dict | None:
    """The cluster's groups under `below_s` of speech, smallest first: how many, how
    much, a sample from each of the first `shown`, and every one as
    [content_id, local_label] so a verdict can leave them all out.
    """
    url = links(store)
    if space is None:
        return None
    idx = space.groups_of(cluster_id)
    if len(idx) < 2:
        return None
    rows = sorted(((float(space.secs[i]), space.keys[i]) for i in idx), key=lambda r: r[0])
    small = [(secs, key) for secs, key in rows if secs < below_s]
    if not small:
        return {"below_s": below_s, "count": 0, "seconds": 0.0, "groups": [], "all": []}
    groups = []
    for secs, (cid, lab) in small[:shown]:
        got = [s for s in store.cluster_samples(cluster_id, 6, modality, content_id=cid)
               if s.get("local_label") in (None, lab)]
        s = got[0] if got else None
        groups.append({"content_id": cid, "local_label": lab, "seconds": round(secs, 1),
                       "sample": ({**s, "url": url(s["external_id"], s["start_pos"])}
                                  if s else None)})
    return {"below_s": below_s, "count": len(small), "seconds": round(sum(s for s, _ in small), 1),
            "groups": groups, "all": [[cid, lab] for _s, (cid, lab) in small]}


STRAY_BITS_SHOWN = 8
# Above this many turns the list is not computed (too slow, and a cluster that size
# is a regular's). The card says it was skipped.
STRAY_BITS_MAX_TURNS = 20000


def stray_bits(store, cfg, cluster_id: int, modality: str = "voice",
               shown: int = STRAY_BITS_SHOWN) -> dict:
    """A cluster's stray bits: per episode, the short runs well outside the span where
    that voice really talks, by the rule `strays` uses. Listed for the reviewer and
    never taken back here: for a regular a bit may be a real interjection.
    """
    url = links(store)
    sc = strays_mod.settings(cfg.section("strays"))
    by_c: dict = defaultdict(list)
    for t in store.cluster_turns(cluster_id, modality):
        by_c[t["content_id"]].append(t)
    runs = []
    for cid, ts in by_c.items():
        idx = sorted(strays_mod.stray_indexes([(float(t["start_pos"]), float(t["end_pos"])) for t in ts], sc))
        run: list = []
        for i in idx:
            if run and float(ts[i]["start_pos"]) - float(ts[run[-1]]["end_pos"]) > sc["gap_s"]:
                runs.append([ts[j] for j in run]); run = []
            run.append(i)
        if run:
            runs.append([ts[j] for j in run])
    secs = lambda r: sum(float(t["end_pos"]) - float(t["start_pos"]) for t in r)  # noqa: E731
    runs.sort(key=lambda r: (r[0]["content_id"], float(r[0]["start_pos"])))
    bits = [{"content_id": r[0]["content_id"], "external_id": r[0]["external_id"], "title": r[0]["title"],
             "start_pos": float(r[0]["start_pos"]), "seconds": round(secs(r), 1),
             "observation_ids": [int(t["observation_id"]) for t in r],
             "url": url(r[0]["external_id"], float(r[0]["start_pos"]))}
            for r in runs[:shown]]
    return {"count": len(runs), "seconds": round(sum(secs(r) for r in runs), 1), "bits": bits,
            "all": [int(t["observation_id"]) for r in runs for t in r]}


def standing(hint, cfg, modality: str = "voice") -> dict:
    """Is this guess worth putting IN THE QUESTION ("Is this X?")?

    * `asks`: the winner's median similarity reaches the bar this deployment NAMES
      people at (`operating_threshold`). Below it the surface asks "Who is this?".
    * `outranked_by`: the winner has the most VOTES while `score` is their median
      similarity, so a runner-up can score higher; such a guess is not asked.

    Deliberately NOT `bucket`: this phrases one sentence, against the naming bar
    rather than the review bands.
    """
    bar = operating_threshold(cfg, modality)
    name = (hint or {}).get("name")
    if not hint or not name or name == "?":
        return {"name": None, "score": None, "share": None, "bar": bar,
                "asks": False, "outranked_by": None}
    # `or 0.0` and not `if score else`: a genuine 0.0 is a real median
    score = float(hint.get("score") or 0.0)
    rivals = [r for r in (hint.get("rivals") or []) if r.get("name")]
    best = max(rivals, key=lambda r: float(r.get("score") or 0.0), default=None)
    beaten = (best if best is not None
              and float(best.get("score") or 0.0) > score else None)
    return {
        "name": name,
        "score": round(score, 3),
        "share": round(float(hint.get("share") or 0.0), 3),
        "bar": bar,
        "asks": bool(score >= bar and beaten is None),
        "outranked_by": ({"name": beaten["name"],
                          "score": round(float(beaten.get("score") or 0.0), 3)}
                         if beaten is not None else None),
    }


def bucket(hint, cfg) -> str:
    """confident / likely / split / weak, from one cluster's vote."""
    r = cfg.section("review")
    if not hint:
        return "weak"
    share, score = hint.get("share", 0.0), hint.get("score", 0.0)
    if share >= float(r.get("batch_confident_share", 0.9)) \
            and score >= float(r.get("batch_confident_score", 0.55)):
        return "confident"
    likely_score = float(r.get("batch_likely_score", 0.45))
    if share >= float(r.get("batch_likely_share", 0.7)) and score >= likely_score:
        return "likely"
    # split is two people sharing a real score; a unanimous vote at a score nothing
    # accepts is a stranger leaning one way: weak.
    if share >= 0.5 and score >= likely_score:
        return "split"
    return "weak"


def by_person(store, cfg, modality: str = "voice", sample: int | None = 200,
              per_person: int = 40) -> dict:
    """The open clusters grouped by who they already vote for: "these 40 vote Alex:
    confirm?". Only confident and likely clusters are offered; split and weak ones
    are counted as held back. Slow enough to be a warm's job, served from the cache.
    """
    url = links(store)
    facts = _Facts(store, cfg, modality, sample=sample)
    rows = _open_clusters(store, cfg, modality, facts)
    hints = facts.hints({r[0] for r in rows})
    unit = 3600.0
    totals = {"open_clusters": len(rows), "open_hours": 0.0,
              "confident_hours": 0.0, "likely_hours": 0.0,
              "split_hours": 0.0, "weak_hours": 0.0}
    people: dict[str, dict] = {}
    for cluster_id, extent, n_content, n_obs in rows:
        hint = hints.get(cluster_id)
        b = bucket(hint, cfg)
        hours = extent / unit
        totals["open_hours"] += hours
        totals[f"{b}_hours"] += hours
        if not hint or hint.get("name") in (None, "?"):
            continue
        person = people.setdefault(hint["name"], {
            "name": hint["name"], "clusters": [], "gain_hours": 0.0,
            "contents": 0, "held": {"split_hours": 0.0, "split_clusters": 0,
                                    "weak_hours": 0.0, "weak_clusters": 0}})
        if b in ("split", "weak"):
            person["held"][f"{b}_hours"] += hours
            person["held"][f"{b}_clusters"] += 1
            continue
        person["gain_hours"] += hours
        person["contents"] += n_content
        person["clusters"].append({
            "cluster_id": cluster_id, "hours": round(hours, 2),
            "content_count": n_content, "observations": n_obs,
            "bucket": b, "share": round(hint["share"], 3),
            "score": round(hint["score"], 3),
            "rivals": [{"name": x["name"], "share": round(x["share"], 3)}
                       for x in hint.get("rivals", [])[:2]],
            "sample": next(iter(
                {**s, "url": url(s["external_id"], s["start_pos"])}
                for s in store.cluster_samples(cluster_id, 1, modality)), None),
        })
    out = []
    for p in people.values():
        if not p["clusters"]:
            continue
        p["clusters"].sort(key=lambda c: -c["hours"])
        p["clusters"] = p["clusters"][:per_person]
        p["gain_hours"] = round(p["gain_hours"], 2)
        for k in ("split_hours", "weak_hours"):
            p["held"][k] = round(p["held"][k], 2)
        out.append(p)
    out.sort(key=lambda p: -p["gain_hours"])
    for k in list(totals):
        if k.endswith("_hours"):
            totals[k] = round(totals[k], 1)
    return {"modality": modality, "people": out, "totals": totals}


def for_content(store, cfg, content_id: int, modality: str = "voice",
                clips: int | None = None) -> dict:
    """One content's review page: its voices, ranked by their share of IT.

    The other direction from `queue` (corpus reach): this asks "is this content
    finished", which finds guests that reach ranking sorts last. Every row carries
    what a verdict here would cost, HERE versus the whole cluster. `samples` come
    from THIS content.
    """
    url = links(store)
    n_clips = clips_for(cfg, clips)
    rows = store.content_clusters(content_id, modality)
    settled_bar = float(cfg.section("review").get("settled_above", 0.9))
    spoken = sum(r["secs_here"] for r in rows)
    named = sum(r["named_here"] for r in rows)
    out = []
    for r in rows:
        share_named = (r["named_here"] / r["secs_here"]) if r["secs_here"] else 0.0
        # A guess needs a basis: `top_share` reads 100% when a single turn is named, so
        # the dominant name is withheld unless it covers a visible share. Withheld HERE so
        # no client has to remember to distrust it.
        of_cluster = ((r.get("top_secs") or 0.0) / r["secs_here"]
                      if r["secs_here"] else 0.0)
        enough = of_cluster >= MIN_GUESS_BASIS
        out.append({
            **r,
            "hours_here": r["secs_here"] / 3600,
            "named_share": round(share_named, 3),
            "named_mostly": r["named_mostly"] if enough else None,
            "top_of_cluster": round(of_cluster, 4),
            "mixed": enough and is_mixed(r),
            # Not a filter: hiding settled clusters makes a mostly done episode look empty.
            "settled": share_named >= settled_bar,
            "samples": [
                {**s, "url": url(s["external_id"], s["start_pos"])}
                for s in store.cluster_samples(r["cluster_id"], n_clips, modality,
                                               content_id=content_id)],
        })
    return {
        "content_id": content_id,
        "modality": modality,
        "clusters": out,
        # seconds, not turns
        "spoken_s": spoken,
        "named_s": named,
        "coverage": round(named / spoken, 3) if spoken else 0.0,
    }


def crops(store, cfg, cluster_id, modality="face", limit=10, seed=None):
    """The crops that represent a cluster, addressable one by one; `contact_sheet`
    composites the same list.

    Random across the cluster's whole span, so a mixed cluster shows both people,
    and ROUND-ROBIN ACROSS GROUPS, because the per-group verdict control can only
    reach the groups on screen: `limit` crops cover `min(limit, groups)` groups. The
    caller still says how many groups it is NOT showing (`coherence.groups`).
    """
    url = links(store)
    import random

    # copied before it is shuffled: `shuffle` is in place, and a store is entitled to
    # hand back something it keeps
    members = list(store.cluster_members(cluster_id, modality=modality,
                                        limit=200))
    random.Random(seed).shuffle(members)
    by_group: dict = {}
    for row in members:
        by_group.setdefault((row.get("content_id"), row.get("local_label")),
                            []).append(row)
    # deal one from each group in turn until `limit` is reached
    ordered: list = []
    while len(ordered) < limit and any(by_group.values()):
        for key in list(by_group):
            if not by_group[key]:
                continue
            ordered.append(by_group[key].pop(0))
            if len(ordered) >= limit:
                break
    root = _crops_root(cfg, store.workspace_slug)
    out = []
    for row in ordered:
        external_id, track = row["external_id"], int(row["track"])
        start = float(row["start_pos"] or 0.0)
        out.append({
            "external_id": external_id,
            "track": track,
            # The GROUP this crop was drawn from: a face group holds several tracks, so a
            # verdict leaving out a group has to name the pair, never the track.
            "content_id": row.get("content_id"),
            "local_label": row.get("local_label"),
            # which observation this crop IS, so an operator can pin it as the portrait
            "observation_id": row.get("observation_id"),
            "end_pos": row.get("end_pos"),
            "start_pos": start,
            # None when nothing was uploaded: deriving a key would name an object that may
            # not exist.
            "key": row.get("crop_key"),
            "path": _on_disk(root, external_id, track),
            "url": url(external_id, start),
        })
    return out


def _crops_root(cfg, workspace):
    """The local crops directory, or None. Checked once per call: a host serving from
    object storage has no `data/` at all.
    """
    from .stages.detect_faces import crops_dir
    # crops_dir answers root/workspace/external_id; its parent is the per-workspace
    # root, and "_" is a placeholder that never escapes.
    root = crops_dir(cfg, workspace,
                     type("C", (), {"external_id": "_", "id": None})()).parent
    return root if root.is_dir() else None


def _on_disk(root, external_id, track):
    """This track's first crop on this machine, or None. The file name carries a
    timestamp the key drops, so finding it is a glob.
    """
    import glob
    if root is None:
        return None
    found = sorted(glob.glob(str(root / external_id / f"{int(track):05d}_*.jpg")))
    return found[0] if found else None


def contact_sheet(store, cfg, rows, path, per_row=10):
    """Write one image showing what each cluster ACTUALLY contains: the stored crops,
    which are what was clustered (a frame at the track's timestamp may be a different
    shot). Sampled at random across the cluster's span.
    """
    import cv2
    import numpy as np

    strips = []
    for r in rows:
        images = []
        for c in crops(store, cfg, r["cluster_id"], "face", limit=per_row):
            img = cv2.imread(c["path"]) if c["path"] else None
            if img is not None:
                images.append(img)
        if not images:
            continue
        blank = np.zeros((112, 112, 3), np.uint8)
        images += [blank] * (per_row - len(images))
        strip = np.hstack(images[:per_row])
        label = np.zeros((28, strip.shape[1], 3), np.uint8)
        cv2.putText(label,
                    f"cluster {r['cluster_id']}  ->  {r['closest_known']}   "
                    f"conf {r['similarity']:.2f}   {r['hours']:.1f}h  "
                    f"{r['content_count']} works",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        strips.append(np.vstack([label, strip]))
    if not strips:
        return None
    cv2.imwrite(str(path), np.vstack(strips))
    return path


def conflicts(store, cluster_id: int, name: str, modality: str = "voice",
              content_id: int | None = None,
              exclude_groups: "list | None" = None) -> list[dict]:
    """Who a person has ALREADY named on what this verdict would write, everyone but
    `name`. Empty when the verdict can land as it is. By name, case-insensitively:
    `entity_id` would get-or-CREATE, and a check must not enrol anyone. Scoped by the
    exclusions, as the verdict is.
    """
    if not hasattr(store, "human_names_on_cluster"):
        return []
    mine = name.strip().lower()
    return [n for n in store.human_names_on_cluster(cluster_id, modality, content_id,
                                                    exclude_groups=exclude_groups)
            if (n.get("name") or "").lower() != mine]


def label(store, cluster_id: int, name: str, modality: str = "voice",
          learn: bool = True, content_id: int | None = None,
          generation: int | None = None, on_conflict: str = "refuse",
          type: str | None = None,
          exclude_groups: "list[tuple[int, str]] | None" = None,
          strays_cfg: dict | None = None,
          exclude_observations: "list[int] | None" = None) -> dict:
    """Name a cluster. The one human gate, as a use case rather than a handler.

    Wrapped in a run because the run's timestamp is the entire mechanism by which a
    name makes `build_prints` and everything downstream stale.

    `modality` is required in spirit: cluster ids collide across modalities.

    `content_id` scopes the verdict to ONE content; other contents still get there
    through `build_prints` -> `attribute`.

    `learn=False` records the CLAIM without the TRAINING (see `HUMAN_ATYPICAL`).

    `generation` is the clustering the reviewer JUDGED; refused when the archive has
    moved on, and required whenever the workspace has a generation.

    `on_conflict`, when a person already named these observations as someone else:
    `refuse` (default), `replace` (their names go, in scope) or `rest` (only the
    unnamed take this name). Every verdict is a ledger row keyed by its run, and
    `undo` takes back exactly that row.
    """
    st = state(store, modality)
    current = st["generation"]["run_id"] if st["generation"] else None
    if current is not None and generation != current:
        raise StaleGeneration(
            f"this verdict was judged against {modality} clustering generation "
            f"{generation if generation is not None else 'unknown'}, and the archive "
            f"is at {current} (finished {st['generation']['finished_at']}): cluster "
            f"{cluster_id} may hold different turns now. Reload and look again.")
    if on_conflict not in ("refuse", "replace", "rest"):
        raise ValueError(f"on_conflict must be refuse, replace or rest, not {on_conflict!r}")
    others = conflicts(store, cluster_id, name, modality, content_id,
                       exclude_groups=exclude_groups)
    if others and on_conflict == "refuse":
        raise NameConflict(others, cluster_id)
    # `type` is the KIND of person this creates (a `caller` never enters the gallery).
    # An existing person keeps their kind: changing it is not a side effect of a label.
    entity_id = store.entity_id(name, type or "person")
    run_id = store.start_run("label")
    try:
        if others and on_conflict == "replace":
            # theirs only: rows an earlier verdict wrote stay that verdict's, so undoing this
            # one cannot take them
            store.unlabel_cluster(cluster_id, modality, content_id=content_id,
                                  entity_ids=[n["entity_id"] for n in others])
        n = store.label_cluster(cluster_id, entity_id, run_id, modality,
                                method=HUMAN if learn else HUMAN_ATYPICAL,
                                content_id=content_id,
                                only_unnamed=bool(others) and on_conflict == "rest",
                                exclude_groups=exclude_groups,
                                exclude_observations=exclude_observations)
        row = (store.record_verdict(run_id, modality, cluster_id, entity_id,
                                    generation_run_id=current, learn=learn,
                                    content_id=content_id, observations=n,
                                    resolution=on_conflict if others else None,
                                    met=others)
               if hasattr(store, "record_verdict") else {})
    finally:
        store.finish_run(run_id)
    # A cluster built around a guest also holds fragments that only resemble them,
    # never judged by the reviewer: for a rare person this run's claims on them are
    # taken back at once. `strays_cfg` None skips it.
    stray_n = 0
    if strays_cfg is not None and modality == "voice":
        sc = strays_mod.settings(strays_cfg)
        if store.entity_human_contents(modality).get(entity_id, 0) <= sc["max_contents"]:
            rows = strays_mod.human_strays(store, sc, entity_id, modality, run_id=run_id)
            stray_n = strays_mod.take_back(store, rows, f"stray of voice cluster {cluster_id}, label run {run_id}")
    gallery.forget(store)  # a label can qualify a person
    return {"cluster_id": cluster_id, "modality": modality, "name": name,
            "entity_id": entity_id, "observations": n, "learn": learn,
            "content_id": content_id, "run_id": run_id, "generation": current,
            "excluded_groups": [list(g) for g in (exclude_groups or [])],
            "excluded_observations": len(exclude_observations or []),
            "written": row.get("written", n), "resolution": row.get("resolution"),
            "strays_taken_back": stray_n,
            "met": row.get("met", others)}


def undo(store, run_id: int) -> dict | None:
    """Take back exactly one verdict: the human assertions its `label` run wrote, and
    nothing else (cluster-level `unlabel` removes every human name in scope). None
    when there is no such verdict in this workspace.
    """
    removed = store.undo_verdict(run_id)
    if removed is None:
        return None
    gallery.forget(store)
    return {**(store.verdict(run_id) or {}), "run_id": run_id, "removed": removed}


def unlabel(store, cluster_id: int, modality: str = "voice",
            content_id: int | None = None) -> dict:
    """Remove the human assertions on a cluster. Records no run: nothing downstream is
    rebuilt from an absence. `content_id` undoes only ONE content's verdict.
    """
    n = store.unlabel_cluster(cluster_id, modality, content_id=content_id)
    gallery.forget(store)
    return {"cluster_id": cluster_id, "modality": modality, "removed": n,
            "content_id": content_id}


def restore_labels(store, path) -> dict:
    """Seed a workspace's gallery from an export, and auto-label clusters by score.

    The cluster -> name mapping is the one thing a rebuild cannot regenerate.
    gallery_override is forced on: membership is normally derived from appearances
    in THIS workspace, and a freshly imported entity has none.
    """
    import json

    return restore_labels_data(store, json.loads(open(path).read()))


def restore_labels_data(store, data: dict) -> dict:
    """restore_labels over an already-loaded export (the management surface gets the
    JSON as a request body).
    """
    import base64

    from .models import Embedding

    run_id = store.start_run("label")
    rows, entities = [], 0
    eid_map = {}
    for e in data["entities"]:
        if not e.get("prints"):
            continue
        eid = store.entity_id(e["name"], e.get("type") or "person")
        eid_map[e["name"]] = eid
        store.set_gallery_override(eid, True)
        gallery.forget(store)
        entities += 1
        for p in e["prints"]:
            rows.append(Embedding(
                id=None, entity_id=eid, modality=p["modality"], model=p["model"],
                model_version=p.get("model_version"), partition=p.get("partition"),
                dim=p["dim"], vec=base64.b64decode(p["vec_b64"]),
                produced_by_run_id=run_id))
    store.add_embeddings(rows)
    store.finish_run(run_id)
    return {"entities": entities, "prints": len(rows)}


def calibrate(store, cfg, modality: str = "voice") -> dict:
    """Measured precision and false-accept, on held-out CONTENT.

    Content-level holdout: turns from one content share mic, room and mix, so a
    per-turn split leaks. Impostors are entities outside the gallery, the "unknown
    person walks in" case precision is blind to.
    """
    from .stages.build_prints import exemplars, era_of
    bucket = cfg.section("cluster").get("era_years", 3)
    per_era = cfg.section("cluster").get("prints_per_era", 1)

    # What counts as held out depends on the modality: a face track belongs to a
    # cluster spanning many contents, so a content-level split would train and test
    # inside the SAME cluster and measure nothing.
    by_cluster = modality != "voice"
    by_entity = defaultdict(lambda: defaultdict(list))
    for entity_id, published_at, vec, _extent, cluster_id in \
            store.labelled_vectors(modality):
        key = cluster_id if by_cluster else (published_at or "")
        if key is None:
            continue
        by_entity[entity_id][key].append((era_of(published_at, bucket), vec))

    gallery_ids, _ = gallery.matrix(store, cfg.section("gallery"), modality)
    in_gallery = set(int(i) for i in gallery_ids)

    train, test, impostor = defaultdict(list), [], []
    for entity_id, groups in by_entity.items():
        keys = sorted(groups, key=lambda k: (k is None, k))
        # An entity with a single group cannot be split, so it serves as the impostor
        # case; without these the false-accept column is empty.
        if entity_id not in in_gallery or len(keys) < 2:
            for k in keys:
                impostor.extend(v for _, v in groups[k])
            continue
        cut = max(1, int(len(keys) * 0.7))
        for k in keys[:cut]:
            for era, v in groups[k]:
                train[(entity_id, era)].append(v)
        for k in keys[cut:]:
            test.extend((entity_id, v) for _, v in groups[k])

    if not test:
        return {"error": "not enough labelled groups per entity yet"}

    ids, mat = [], []
    for (entity_id, _era), embs in train.items():
        for v in exemplars(np.stack(embs), per_era):
            ids.append(entity_id)
            mat.append(v)
    ids, mat = np.array(ids), np.stack(mat)

    truth = np.array([t[0] for t in test])
    sims = np.stack([t[1] for t in test]) @ mat.T
    best = sims.argmax(axis=1)
    pred, score = ids[best], sims[np.arange(len(best)), best]
    imp_score = (np.stack(impostor) @ mat.T).max(axis=1) if impostor else None

    def row(t: float) -> dict:
        keep = score >= t
        return {
            "threshold": t,
            "coverage": float(keep.mean()),
            "precision": float((pred[keep] == truth[keep]).mean()) if keep.any() else 0.0,
            "false_accept": float((imp_score >= t).mean()) if imp_score is not None else None,
        }

    # The OPERATING POINT is computed at the exact configured value, and lifted to the
    # top level because that is what the console reads.
    at = operating_threshold(cfg, modality)
    point = row(at)
    return {
        "modality": modality,
        "threshold": at,
        "precision": point["precision"],
        "false_accept": point["false_accept"],
        "coverage": point["coverage"],
        "tested": len(test),
        "held_out_observations": len(test),
        "entities": len(set(truth)),
        "impostor_observations": len(impostor),
        "ceiling": float((pred == truth).mean()),
        "table": [row(t) for t in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)],
    }


def operating_threshold(cfg, modality: str) -> float:
    """The `min_assign` this deployment names people at, per modality: the two were
    measured separately and differ.
    """
    section = "attribute" if modality == "voice" else "identify_faces"
    return float(cfg.section(section).get("min_assign", 0.5))
