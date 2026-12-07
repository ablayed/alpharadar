"""In-memory witness for prospective catalyst receipts. No network or market inputs."""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import re


def utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("naive timestamp")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class Revision:
    source_event: str
    revision: str
    state: str
    digest: str
    publication: datetime | None = None
    common_event: str | None = None
    linkage_evidence: str | None = None

    def __post_init__(self):
        if self.state not in {"planned", "confirmed", "withdrawn"}:
            raise ValueError("invalid event state")
        if not self.source_event.strip() or not self.revision.strip():
            raise ValueError("blank event or revision")
        if not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise ValueError("content hash required")
        if bool(self.common_event) != bool(self.linkage_evidence):
            raise ValueError("cross-source identity requires reviewed explicit evidence")
        if self.publication is not None:
            object.__setattr__(self, "publication", utc(self.publication))


@dataclass(frozen=True)
class Observation:
    source: str
    row: Revision
    first_receipt: datetime
    scope: str
    prior_revision_absence_receipt: datetime | None
    onset_uncertain: bool

    @property
    def group(self):
        # Reviewed common IDs are distinct from source-local identities.
        if self.row.common_event:
            return ("reviewed", self.row.common_event)
        return ("local", self.source, self.row.source_event)


class Journal:
    def __init__(self, max_gap: timedelta):
        if max_gap <= timedelta():
            raise ValueError("positive gap required")
        self.max_gap = max_gap
        self.last_receipt = None
        self.success = {}
        self.failure = {}
        self.incomplete = {}
        self.observations = {}
        self.conflict = {}
        self.repeats = []

    def poll(
        self,
        source: str,
        received: datetime,
        rows: tuple[Revision, ...] | None,
        *,
        scope: str,
        scope_complete: bool = False,
    ) -> bool:
        """Record receipt of a snapshot, or an outage (rows=None).

        A completeness assertion must cover the requested, stable scope, not
        just all items returned by a rolling feed, a page or a cache. With no
        proof of scope completeness, callers must leave scope_complete=False.
        Publication metadata is never used as a receipt clock.
        """
        received = utc(received)
        if not source.strip() or not scope.strip():
            raise ValueError("missing source or scope")
        if self.last_receipt is not None and received <= self.last_receipt:
            raise ValueError("non-monotone receipt")
        if rows is None and scope_complete:
            raise ValueError("an outage cannot prove scope completeness")
        self.last_receipt = received
        if rows is None:
            self.failure[source] = received
            return False
        scope_key = (source, scope)
        prior = self.success.get(scope_key)
        failed = self.failure.get(source)
        partial = self.incomplete.get(scope_key)
        fresh = {}
        conflicts = set()
        for row in rows:
            key = (source, row.source_event, row.revision)
            old = self.observations.get(key)
            existing = old.row if old else fresh.get(key)
            if key in self.conflict or existing is not None and existing != row:
                conflicts.add(key)
            fresh[key] = row
        if conflicts:
            for key in conflicts:
                self.conflict.setdefault(key, received)
            self.failure[source] = received
            return False
        for key, row in fresh.items():
            if key in self.observations:
                self.repeats.append((key, received))
                continue
            # A complete prior snapshot only establishes absence in its own
            # scope, at one receipt, for this source revision only. An earlier
            # revision of the underlying event may already have been visible.
            uncertain = (
                prior is None
                or not scope_complete
                or received - prior > self.max_gap
                or any(at is not None and at > prior for at in (failed, partial))
            )
            self.observations[key] = Observation(source, row, received, scope, prior, uncertain)
        if scope_complete:
            self.success[scope_key] = received
        else:
            self.incomplete[scope_key] = received
        return True

    def as_of(self, cutoff):
        cutoff = utc(cutoff)
        return tuple(x for key, x in self.observations.items()
                     if x.first_receipt <= cutoff
                     and (key not in self.conflict or cutoff < self.conflict[key]))
