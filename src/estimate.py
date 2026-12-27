"""What a request would run and cost, before it is made.

Units are counted, never guessed: for `trait_findings` a video's stretches and a
document's pages each content still lacks for the asked traits (from its
transcript or text, or from its length before there is one); for the other paid
capabilities the hours of content. Money only where the deployment prices a
capability: `costs.<capability>.usd_per_unit`, or for `trait_findings` a price
per unit (`costs.trait_findings: {stretch, page}`), since a page and a stretch
cost differently.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from . import moment_traits as mt
from . import scheduler as scheduler_mod
from .stages import document_traits as dt_stage
from .stages import moment_traits as mt_stage

DEFAULT_UNIT = "hour"


def _units(store, cap: str, content, params: dict) -> tuple[float | None, str]:
    """(units, what a unit is); units None when it cannot be counted: no
    transcript or text yet, and no known length."""
    if cap == "trait_findings":
        if mt_stage.is_document(content):
            _traits, todo = dt_stage.pending(store, content, params.get(cap))
            if todo or dt_stage.passages_of(store, content):
                return float(len(todo)), "page"
            # not read yet: a PDF says its page count at upload
            pages = ((content.metadata or {}).get("pages") or {}).get("count")
            return (float(pages) if pages else None), "page"
        _traits, todo = mt_stage.pending(store, content, params.get(cap))
        if todo or mt_stage.lines_of(store, content):
            return float(len(todo)), "stretch"
        # not transcribed yet: every stretch of its length
        return (float(math.ceil(float(content.extent) / mt.STEP_S)) if content.extent else None), "stretch"
    return (float(content.extent) / 3600.0 if content.extent else None), DEFAULT_UNIT


def _rate(costs: dict, cap: str, unit: str):
    """The price of one unit, or None where it is not priced. Read under the
    names prices had before #49 too."""
    got = costs.get(cap) or {}
    if unit in got:
        return got[unit]
    if cap == "trait_findings":
        legacy = {"stretch": "moment_traits", "page": "document_traits"}[unit] if unit in ("stretch", "page") else None
        return (costs.get(legacy) or {}).get("usd_per_unit") if legacy else None
    return got.get("usd_per_unit")


def estimate(store, cfg, capabilities: list[str], params: dict, content_ids: list[int]) -> dict:
    request = {"capabilities": capabilities, "params": params, "content_ids": content_ids,
               "created_at": datetime.now(timezone.utc).isoformat()}
    states = scheduler_mod.Scheduler(store).request_states(request)
    costs = cfg.section("costs") or {}
    out, total, unpriced, unknown = [], 0.0, [], []
    for cap in scheduler_mod.expand(capabilities):
        runs = [s["content_id"] for s in states if s["capabilities"].get(cap) in ("pending", "failed")]
        row = {"name": cap, "contents": len(runs),
               "not_viable": sum(1 for s in states if s["capabilities"].get(cap) == "not_viable"),
               "paid": cap in scheduler_mod.PAID_CAPABILITIES}
        if row["paid"]:
            counted = [_units(store, cap, store.get_content(cid), params) for cid in runs]
            by_unit: dict[str, float] = {}
            for n, unit in counted:
                by_unit[unit] = by_unit.get(unit, 0.0) + (n or 0.0)
            # one unit when the contents agree, as before; "mixed" with the parts otherwise
            unit = next(iter(by_unit)) if len(by_unit) == 1 else ("mixed" if by_unit else DEFAULT_UNIT)
            if any(n is None for n, _u in counted):
                # an unknown length is not a free one
                unknown.append(cap)
                row.update(units=None, unit=unit, usd=None)
            else:
                rates = {u: _rate(costs, cap, u) for u in by_unit}
                priced = all(r is not None for r in rates.values())
                usd = sum(by_unit[u] * float(rates[u]) for u in by_unit) if priced else None
                row.update(units=round(sum(by_unit.values()), 2), unit=unit,
                           usd=round(usd, 2) if usd is not None else None)
                if len(by_unit) > 1:
                    row["by_unit"] = {u: round(n, 2) for u, n in by_unit.items()}
                if not priced and sum(by_unit.values()):
                    unpriced.append(cap)
                total += row["usd"] or 0.0
        out.append(row)
    return {"capabilities": out, "usd": round(total, 2), "unpriced": unpriced, "unknown": unknown}
