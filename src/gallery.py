"""Who is allowed to compete for a turn.

Membership is derived, never stored: an entity qualifies on how many contents
it appears in OR on total extent. `gallery_override` forces the answer either
way. The rule decides which voiceprints exist, so a second copy of it that
drifts does not error, it renames people: keep it here only.
"""
import threading
import time
import weakref
from typing import Any

import numpy as np

#: How long a computed roster stands before it is read again: the read is a
#: full aggregate over the archive. A person's own action never waits on it
#: (`forget()` runs on label, unlabel, override and purge); machine writes
#: deliberately do not invalidate, and the next pass re-attributes anyway.
ROSTER_TTL_S = 300.0

#: The gallery-config keys `qualifies` reads; the roster is keyed on them, so
#: a changed rule is a new roster.
ROSTER_KEYS = ("min_appearances", "min_total_extent", "rule", "exclude_types")

#: store -> {(modality, gallery config): (read at, roster)}. Weakly keyed by the
#: store itself: an id is reused once its object is freed, and a new store would
#: then be served the old one's roster.
_roster: "weakref.WeakKeyDictionary[Any, dict[tuple, tuple[float, frozenset]]]" = \
    weakref.WeakKeyDictionary()
#: One reader at a time per cold roster, so concurrent lanes do not both pay
#: the read.
_roster_lock = threading.Lock()


def allowed(store, gallery_cfg, modality: str = "voice") -> frozenset:
    """The entity ids that qualify for the gallery, read at most once per
    `ROSTER_TTL_S` per store and modality."""
    key = (modality, tuple(str(gallery_cfg.get(k)) for k in ROSTER_KEYS))
    hit = _roster.get(store, {}).get(key)
    now = time.monotonic()
    if hit is not None and now - hit[0] < ROSTER_TTL_S:
        return hit[1]
    with _roster_lock:
        hit = _roster.get(store, {}).get(key)   # whoever held the lock may have filled it
        now = time.monotonic()
        if hit is not None and now - hit[0] < ROSTER_TTL_S:
            return hit[1]
        roster = frozenset(r["entity_id"] for r in store.entity_gallery_stats(modality)
                           if qualifies(r, gallery_cfg))
        _roster.setdefault(store, {})[key] = (now, roster)
        return roster


def forget(store=None) -> None:
    """Drop the remembered roster for one store, or every store. Call it
    wherever a PERSON changes who qualifies."""
    if store is None:
        _roster.clear()
        return
    _roster.pop(store, None)


def qualifies(row, gallery_cfg) -> bool:
    """`row` carries appearances, extent and override for ONE modality."""
    # An excluded type never competes, even over an explicit override: to force
    # one in, change its type.
    if row.get("type") in set(gallery_cfg.get("exclude_types") or ()):
        return False
    override = row.get("gallery_override")
    if override is not None:
        return bool(override)
    by_appearances = row.get("appearances", 0) >= gallery_cfg.get("min_appearances", 3)
    by_extent = row.get("extent", 0.0) >= gallery_cfg.get("min_total_extent", 300)
    if gallery_cfg.get("rule", "any") == "all":
        return by_appearances and by_extent
    return by_appearances or by_extent


def matrix(store, gallery_cfg, modality: str = "voice"):
    """-> (entity_id array, print matrix) for entities that qualify.

    One row per PRINT, not per entity: prints are per-era, so an entity with
    four eras contributes four rows under the same id.
    """
    roster = allowed(store, gallery_cfg, modality)
    ids, vecs = [], []
    for entity_id, vec in store.entity_vectors(modality):
        if entity_id in roster:
            ids.append(entity_id)
            vecs.append(vec)
    if not ids:
        return np.array([]), np.zeros((0, 0), dtype="float32")
    return np.array(ids), np.stack(vecs)
