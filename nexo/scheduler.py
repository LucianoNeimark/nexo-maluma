"""One FedAvg round. Assignments can move between processes, partitions cannot change."""
import random
import secrets
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .tasks import SPLIT_SEED, MAX_BATCH_ROWS


def partition_indices(rows, count):
    """Positions, not text or device identifiers, survive coordinator transfers."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["label"]].append(index)
    rng = random.Random(SPLIT_SEED)
    shards = [[] for _ in range(count)]
    index = 0
    for group in groups.values():
        rng.shuffle(group)
        for item in group:
            shards[index % count].append(item)
            index += 1
    for shard in shards:
        rng.shuffle(shard)
    return shards


def split_rows(rows, count):
    return [[rows[i] for i in part] for part in partition_indices(rows, count)]


def plan(rows, workers):
    count = max(workers, (len(rows) + MAX_BATCH_ROWS - 1) // MAX_BATCH_ROWS)
    return partition_indices(rows, min(count, len(rows)))


@dataclass
class Lease:
    index: int
    job: str
    deadline: float
    delivered: bool = False
    hard_deadline: float = 0


class Round:
    """All calls happen on the ASGI loop. No awaits during a lease transition."""

    def __init__(self, parts, roster, run, now, lease_seconds, timeout, *, resumed):
        self.parts = parts
        self.pending = deque(range(len(parts)))
        self.inflight: dict[str, Lease] = {}
        self.accepted = {}
        self.attempts = [0] * len(parts)
        self.lease_seconds, self.timeout = lease_seconds, timeout
        self.idle_deadline = now + timeout
        # Heartbeats alone cannot keep a wedged training process alive forever.
        self.progress_deadline = now + 3 * timeout
        self.owners = {}
        # Only the initial assignments can safely reuse the logical id. On a
        # resumed round an old process might still have a valid v1 result.
        for uid in roster:
            if not self.pending:
                break
            self._assign(uid, now, None if resumed else run)

    def _assign(self, uid, now, job=None):
        i = self.pending.popleft()
        self.attempts[i] += 1
        self.inflight[uid] = Lease(i, job or secrets.token_hex(16), now + self.lease_seconds)

    def expire(self, now):
        for uid, lease in list(self.inflight.items()):
            if lease.deadline <= now:
                self.withdraw(uid)

    def withdraw(self, uid):
        lease = self.inflight.pop(uid, None)
        if lease:
            self.pending.append(lease.index)

    def poll(self, uid, now):
        self.expire(now)
        if uid not in self.inflight and self.pending:
            self._assign(uid, now)
        lease = self.inflight.get(uid)
        if lease and not lease.delivered:
            lease.delivered = True
            lease.hard_deadline = now + 2 * self.timeout
            # Delivery alone is not progress. A v1 worker slower than the
            # lease must not keep the run alive by requesting retries.
            lease.deadline = now + self.lease_seconds
        return lease

    def current(self, uid, job, now):
        self.expire(now)
        lease = self.inflight.get(uid)
        return lease if lease and lease.delivered and lease.job == job else None

    def _renew(self, lease, now):
        lease.deadline = min(now + self.lease_seconds, lease.hard_deadline)
        self.idle_deadline = min(now + self.timeout, self.progress_deadline)

    def heartbeat(self, uid, job, now):
        lease = self.current(uid, job, now)
        if not lease:
            return False
        self._renew(lease, now)
        return True

    def accept(self, uid, job, values, now):
        lease = self.current(uid, job, now)
        if not lease:
            return None
        del self.inflight[uid]
        self.accepted[lease.index] = values
        self.owners[lease.index] = uid
        self.idle_deadline = now + self.timeout
        self.progress_deadline = now + 3 * self.timeout
        return lease.index

    @property
    def complete(self):
        return len(self.accepted) == len(self.parts)

    def aggregate(self):
        if not self.complete:
            raise ValueError("Quedan particiones pendientes.")
        # Reproducible summation independent of result arrival order.
        return np.average([self.accepted[i] for i in range(len(self.parts))], axis=0,
                          weights=[len(part) for part in self.parts]).astype("<f4")
