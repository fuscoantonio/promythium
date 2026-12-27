"""Host executors and capability persists.

Host work is `execute(ctx: StageContext) -> None`, registered by ledger name.
Engine results land through `persist(store, cfg, content, run_id, body, log)`,
registered by capability, with `payload` functions building store-derived
inputs. Nothing here may import a model library at module level.
"""
from .base import (PAYLOADS, PERSISTS, REGISTRY, StageContext,  # noqa: F401
                   get_executor, get_payload, get_persist, register,
                   register_payload, register_persist)

# imported for side effects: each module registers itself
from . import (chapters, frames, transcribe, diarize, detect_faces,  # noqa: F401,E402
               embed_faces, embed_frames, ocr_frames, retain, cluster,  # noqa: F401,E402
               build_prints, identify_faces, link_identities, segment, attribute,  # noqa: F401,E402
               embed, index, analyze, sections, readings, section_activities, content_summaries, moment_traits,  # noqa: F401,E402
               embed_sections, entity_mentions, entity_readings, word_counts, entity_stats, index_onscreen, index_readings,
               settle_by_vote, vote_clusters, documents, document_traits)  # noqa: F401,E402

__all__ = ["PAYLOADS", "PERSISTS", "REGISTRY", "StageContext",
           "get_executor", "get_payload", "get_persist",
           "register", "register_payload", "register_persist"]
