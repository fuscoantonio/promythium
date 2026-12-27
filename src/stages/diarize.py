"""Who spoke when, plus one voice embedding per turn.

Per-content labels (SPEAKER_00...) are NOT consistent across content; `cluster`
links them. The stored model name comes from the embedder the RESULT reports,
because only the engine knows what actually ran.
"""
from promythium_engine.types import Diarization, decode
from ..models import Embedding, Observation
from .base import register_persist


@register_persist("diarization")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    result = decode(body, Diarization)
    embedder = result.embedder or cfg.section("diarize").get("embedder", "")
    embedder_tag = embedder.split("/")[-1]

    observations = [
        Observation(
            id=None, content_id=content.id, locator_type="seconds",
            start_pos=turn.start, end_pos=turn.end, modality="voice",
            evidence_type="diarized_turn", local_label=turn.label,
            produced_by_run_id=run_id)
        for turn in result.turns]

    obs_ids = store.replace_observations(content.id, observations,
                                         modality="voice", run_id=run_id)

    embeddings = [
        Embedding(id=None, observation_id=oid, modality="voice",
                  model=embedder_tag, dim=len(turn.vector),
                  vec=turn.vector.tobytes(), produced_by_run_id=run_id)
        for oid, turn in zip(obs_ids, result.turns) if turn.vector is not None]
    store.add_embeddings(embeddings)

    rtf = (content.extent or 0) / result.elapsed_s if result.elapsed_s else 0
    voices = len({o.local_label for o in observations})
    log(f"  dia  {len(observations):>7,} turns, {voices} local voices, "
        f"{len(embeddings)} embedded  ({rtf:.0f}x realtime)")
