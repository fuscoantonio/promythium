"""The database queue, behind the Queue port.

The DB is the queue (`run` + `claim_work` + `idx_run_claim`); this adapter only
adds the seam, so a message broker would be a new adapter, not a rewrite.
"""


class StoreQueue:
    """Claims are run rows in the store this queue wraps."""

    def __init__(self, store):
        self.store = store

    def claim(self, stage: str, content_id: int | None = None,
              lease_s: float = 900.0,
              request_id: int | None = None) -> int | None:
        return self.store.claim_work(stage, content_id, lease_s,
                                     request_id=request_id)

    def heartbeat(self, run_id: int) -> bool:
        return self.store.heartbeat(run_id)

    def finish(self, run_id: int, status: str = "done",
               error: str | None = None) -> bool:
        return self.store.finish_run(run_id, status, error)
