"""Another workspace's gallery, borrowed (#57): its people and their prints,
copied into this one so attribution names them here too. A workaround the
owner asked for, where the same people are already labelled elsewhere.

No HTTP and no config read here: two stores in, counts out.
"""
from . import gallery
from .models import Embedding

#: The model each modality's prints are built with, as `build_prints` names it.
MODELS = {"voice": "ecapa-voxceleb", "face": "vit_tiny_arcface_ms1mv3"}
MARK = "borrowed:"
#: The ledger name of a borrow: an operator's action, never scheduled.
STAGE = "borrow_gallery"


def borrow(source, target, gallery_cfg, source_slug: str, modalities=("voice", "face")) -> dict:
    """Copy every person who qualifies for `source`'s gallery and has a print,
    found or made by name in `target` and forced into its gallery. The prints
    borrowed before are replaced, so this is re-run when the source improves."""
    names = {e.id: e for e in source.get_entities()}
    out = {"people": 0, "prints": {}, "refused": []}
    # the run the copies were made by, as every print names one; closed as failed
    # if the copy breaks, or it would hold the claim against every later borrow
    run_id = target.start_run(STAGE, None)
    try:
        here: dict[int, int] = {}
        for modality in modalities:
            roster = gallery.allowed(source, gallery_cfg, modality)
            rows = []
            for entity_id, vec in source.entity_vectors(modality):
                person = names.get(entity_id)
                if entity_id not in roster or person is None:
                    continue
                if entity_id not in here:
                    try:
                        here[entity_id] = target.entity_id(person.name, person.type)
                    except ValueError:
                        # purged here: not enrolled again
                        out["refused"].append(person.name)
                        here[entity_id] = -1
                        continue
                    target.set_gallery_override(here[entity_id], True)
                    target.set_entity_metadata(here[entity_id], {"borrowed_from": {"workspace": source_slug,
                                                                                   "entity_id": entity_id}})
                if here[entity_id] < 0:
                    continue
                rows.append(Embedding(id=None, entity_id=here[entity_id], modality=modality,
                                      model=MODELS.get(modality, modality), model_version=MARK + source_slug,
                                      partition=MARK + source_slug, dim=len(vec), vec=vec.astype("float32").tobytes(),
                                      produced_by_run_id=run_id))
            target.clear_entity_embeddings(modality, borrowed=True)
            if rows:
                target.add_embeddings(rows)
            out["prints"][modality] = len(rows)
        out["people"] = sum(1 for v in here.values() if v >= 0)
        out["refused"] = sorted(set(out["refused"]))
    except BaseException:
        target.finish_run(run_id, "failed")
        raise
    target.finish_run(run_id, "done")
    gallery.forget(target)
    return out
