"""One person's prints, gallery standing and last pass, as the operator needs
to see them.

Pure: takes rows and returns a report; the endpoint does only I/O. Policy
(config) and per-person exceptions (`gallery_override`, `print_floor_override`)
are reported separately and never blurred: an override admits something
forcibly without changing the configuration.
"""
from collections import defaultdict
from dataclasses import dataclass, field

from .stages.build_prints import MIN_PRINT_S, era_of

#: The metadata key an operator's exception lives under, shared by the stage
#: that honours it and the page that sets it.
PRINT_FLOOR_OVERRIDE = "print_floor_override"


@dataclass(frozen=True)
class Era:
    era: str
    labelled_s: float
    has_print: bool
    state: str          # printed | pending | below_floor | forced | none


@dataclass(frozen=True)
class GalleryReason:
    state: str          # in | out
    how: str            # kind | override | rule
    appearances: int
    extent_s: float
    failing: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Report:
    entity_id: int
    name: str
    eras: list[Era]
    gallery: GalleryReason
    print_floor_forced: bool
    #: Named turns written after the last print build: work the archive has
    #: not learned from yet.
    labels_since_pass: int
    last_pass_at: str | None


def eras_for(entity_id: int, labelled: list[tuple[int, str | None, float]],
             prints: list[tuple[int, str | None]], bucket: int, floor: float,
             forced: bool, prints_built_at: str | None,
             newest_label_at: str | None) -> list[Era]:
    """Per era: how much this person is named for, and whether a print exists.

    `state` says what the operator can do about it, which is the point:

      printed      a print exists for this era
      pending      enough evidence, no print yet: the pass has not run since
      below_floor  under `min_print_s`; the floor is doing its job
      forced       under the floor, but the operator's exception admits it
      none         nothing named in this era
    """
    secs: dict[str, float] = defaultdict(float)
    for eid, published_at, extent in labelled:
        if eid == entity_id:
            secs[era_of(published_at, bucket)] += extent
    have = {part for eid, part in prints if eid == entity_id}

    out = []
    for era in sorted(set(secs) | have):
        s = secs.get(era, 0.0)
        printed = era in have
        if printed:
            state = "printed"
        elif s <= 0:
            state = "none"
        elif s < floor and not forced:
            state = "below_floor"
        elif s < floor and forced:
            state = "forced"
        else:
            # Not run yet or run before these labels: the operator's move is the
            # same, so one word covers both.
            state = "pending"
        out.append(Era(era, round(s, 1), printed, state))
    return out


def gallery_reason(row: dict, gallery_cfg: dict) -> GalleryReason:
    """Why this person is in or out: the failing condition, not just the
    verdict. Mirrors `gallery.qualifies` clause for clause."""
    app = int(row.get("appearances") or 0)
    ext = float(row.get("extent") or 0.0)
    # The kind is checked first, before any override, as `gallery.qualifies` does.
    kind = row.get("type")
    excluded = set(gallery_cfg.get("exclude_types") or ())
    if kind in excluded:
        return GalleryReason("out", "kind", app, ext, [f"{kind}s never enter the gallery"])
    override = row.get("gallery_override")
    if override is not None:
        return GalleryReason("in" if override else "out", "override", app, ext, [])
    min_app = int(gallery_cfg.get("min_appearances", 3))
    min_ext = float(gallery_cfg.get("min_total_extent", 300))
    rule = gallery_cfg.get("rule", "any")
    failing = []
    if app < min_app:
        failing.append(f"appearances {app} < {min_app}")
    if ext < min_ext:
        failing.append(f"extent {ext:.0f}s < {min_ext:.0f}s")
    passes = (not failing) if rule == "all" else (len(failing) < 2)
    return GalleryReason("in" if passes else "out", "rule", app, ext,
                         [] if passes else failing)


def report(entity, labelled, prints, gallery_row: dict, gallery_cfg: dict,
           cluster_cfg: dict, prints_built_at: str | None,
           newest_label_at: str | None, labels_since_pass: int) -> Report:
    forced = bool((entity.metadata or {}).get(PRINT_FLOOR_OVERRIDE))
    bucket = int(cluster_cfg.get("era_years", 3))
    floor = float(cluster_cfg.get("min_print_s", MIN_PRINT_S))
    return Report(
        entity_id=entity.id, name=entity.name,
        eras=eras_for(entity.id, labelled, prints, bucket, floor, forced,
                      prints_built_at, newest_label_at),
        gallery=gallery_reason(gallery_row, gallery_cfg),
        print_floor_forced=forced,
        labels_since_pass=labels_since_pass,
        last_pass_at=prints_built_at)


def as_dict(r: Report) -> dict:
    return {
        "entity_id": r.entity_id, "name": r.name,
        "eras": [e.__dict__ for e in r.eras],
        "gallery": {**r.gallery.__dict__},
        "print_floor_forced": r.print_floor_forced,
        "labels_since_pass": r.labels_since_pass,
        "last_pass_at": r.last_pass_at,
    }
