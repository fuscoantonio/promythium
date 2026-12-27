"""Complete linkage over only the pairs within the cut threshold.

An all-pairs distance matrix does not fit in memory at archive scale. For
complete linkage a merge height is the merged cluster's diameter, so pairs
further apart than the cut never influence a merge below it: dropping them is
exact, not an approximation.

Sweeping pairs by increasing distance and merging two clusters the moment every
cross pair between them has been seen reproduces the same merges, at the same
heights, in the same order, as `scipy.linkage`. Only exact distance ties may
order differently.
"""
from __future__ import annotations

import numpy as np

#: Rows of the distance matrix computed per block. Peak allocation is
#: `block * n` float32, bounded by the block, never by the corpus.
BLOCK = 1024


def neighbour_pairs(X: np.ndarray, t: float, block: int = BLOCK, beat=None):
    """-> (u, v, d) for every pair with cosine distance <= t, u < v.

    `X` must be L2-normalised, so the cosine distance is `1 - X @ X.T`.
    `beat` is called once per block: the compute holds the GIL inside BLAS, and
    a lease heartbeat that never runs lets the lease expire under live work.
    """
    n = len(X)
    if n < 2:
        return (np.empty(0, np.int32),) * 2 + (np.empty(0, np.float32),)
    X = np.ascontiguousarray(X, dtype=np.float32)
    us, vs, ds = [], [], []
    for i in range(0, n, block):
        d = 1.0 - X[i:i + block] @ X.T
        # upper triangle only: row i+r contributes columns above it
        r, c = np.nonzero(d <= t)
        keep = c > (r + i)
        r, c = r[keep] + i, c[keep]
        us.append(r.astype(np.int32))
        vs.append(c.astype(np.int32))
        ds.append(d[r - i, c].astype(np.float32))
        if beat is not None:
            beat()
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ds)


def complete_labels(n: int, u, v, d, beat=None, beat_every: int = 2_000_000):
    """Cluster labels, 1..k, identical to cutting a complete-linkage
    dendrogram at the threshold the pairs were selected with.

    The pairs are every pair within the threshold; anything absent is above it
    and never merges. Labels are assigned in first-appearance order so the
    numbering is a function of the input, not of dictionary iteration.
    """
    parent = np.arange(n, dtype=np.int32)
    size = np.ones(n, dtype=np.int64)
    # {root: {other root: cross pairs seen}}, only pairs an edge has touched
    seen: dict[int, dict[int, int]] = {}

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:          # path compression, iterative
            parent[x], x = root, parent[x]
        return int(root)

    def union(a: int, b: int) -> None:
        """Merge b into a (the larger) and fold b's cross counts in.

        Every neighbour of b holds a count keyed by b; those back-references
        are repaired here, or the pair they belong to never completes.
        """
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        ta, tb = seen.setdefault(a, {}), seen.pop(b, {})
        ta.pop(b, None)
        tb.pop(a, None)
        for c, cnt in tb.items():
            total = ta.get(c, 0) + cnt
            ta[c] = total
            other = seen.get(c)
            if other is not None:
                other.pop(b, None)
                other[a] = total

    # One merge per completed pair, never a cascade: when a and b merge, every
    # other pair (a, c) and (b, c) is still incomplete, so no second pair can
    # complete at this height.
    order = np.argsort(d, kind="stable")
    u, v = np.asarray(u)[order], np.asarray(v)[order]
    for k in range(len(u)):
        if beat is not None and k and k % beat_every == 0:
            beat()
        a, b = find(int(u[k])), find(int(v[k]))
        if a == b:
            continue
        count = seen.setdefault(a, {}).get(b, 0) + 1
        if count < size[a] * size[b]:
            seen[a][b] = count
            seen.setdefault(b, {})[a] = count
            continue
        union(a, b)

    labels = np.zeros(n, np.int32)
    nxt, given = 1, {}
    for i in range(n):
        r = find(i)
        if r not in given:
            given[r] = nxt
            nxt += 1
        labels[i] = given[r]
    return labels
