"""The two contracts under stages/: host executors, and capability persists.

A host executor receives a StageContext and nothing else (no globals, no
module-level connection). A capability persist turns the plain data an engine
posted into rows; it never calls an engine. Nothing under stages/ may import a
model library at module level: the scheduler and API import this package.
"""
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class StageContext:
    store: Any                      # ports.Store
    cfg: Any                        # config.Config
    content: Any = None             # models.Content, None for workspace-wide stages
    run_id: int | None = None
    log: Callable[[str], None] = print
    extra: dict = field(default_factory=dict)
    stage: str | None = None

    def unchanged(self, inputs) -> bool:
        """Record the digest of what this run read, and say whether the last
        done run of this unit read the same. A stage that gets True returns
        without writing; this is exact because stages are deterministic."""
        if self.run_id is None or self.stage is None:
            return False
        d = inputs if isinstance(inputs, str) else digest(inputs)
        before = self.store.last_inputs(self.stage, self.content.id if self.content else None)
        self.store.record_inputs(self.run_id, d)
        return before == d


def digest(obj) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     default=str, ensure_ascii=False).encode()).hexdigest()[:32]


Executor = Callable[[StageContext], None]
REGISTRY: dict[str, Executor] = {}

# capability name -> persist(store, cfg, content, run_id, body, log); `body` is
# the engine's posted result, still jsonable, and each persist decodes it.
Persist = Callable[..., None]
PERSISTS: dict[str, Persist] = {}

# capability name -> payload(store, cfg, content), for capabilities whose input
# comes from the store, not media. The result echoes the payload's pairing ids,
# so the host holds no state between claim and result.
Payload = Callable[..., dict]
PAYLOADS: dict[str, Payload] = {}


def register(stage: str):
    def wrap(fn: Executor) -> Executor:
        REGISTRY[stage] = fn
        return fn
    return wrap


def register_persist(capability: str):
    def wrap(fn: Persist) -> Persist:
        PERSISTS[capability] = fn
        return fn
    return wrap


def register_payload(capability: str):
    def wrap(fn: Payload) -> Payload:
        PAYLOADS[capability] = fn
        return fn
    return wrap


def get_executor(stage: str) -> Executor | None:
    return REGISTRY.get(stage)


def get_persist(capability: str) -> Persist | None:
    from ..scheduler import canonical
    return PERSISTS.get(canonical(capability))


def get_payload(capability: str) -> Payload | None:
    from ..scheduler import canonical
    return PAYLOADS.get(canonical(capability))
