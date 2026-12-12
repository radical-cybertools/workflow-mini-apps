"""The run's events, as RHAPSODY telemetry events named ``impeccable.<Name>``."""

from rhapsody.telemetry.events import define_event, make_event

from . import clock

SCHEMA = "impeccable/1"

NAMES = (
    "RunStarted",
    "TargetStarted",
    "ModelCall",
    "DecisionRejected",
    "DecisionCommitted",
    "ExecutorStarted",
    "WorkerStarted",
    "ResultReady",
    "TaskDone",
    "TaskFailed",
    "EvidenceUsable",
    "TargetEnded",
    "RunEnded",
)

# The field set every event shares; a field an event does not use keeps its empty default.
_FIELDS = dict(
    schema=(str, SCHEMA),
    mode=str,
    run_id=str,
    pair_id=str,
    target=str,
    level=str,
    agent=str,
    t_mono_ns=int,
    clock_domain=str,
    host=str,
    pid=int,
    decision_id=str,
    logical_task_id=str,
    tool_call_id=str,
    evidence_ids=(list, None),
    parent_ids=(list, None),
    action=str,
    stage=str,
    compounds=(list, None),
    actor=str,
    attempt=int,
    payload_hash=str,
    config_hash=str,
    outcome=str,
    t_admit_wall=float,
    model=str,
    provider=str,
    prompt_tokens=int,
    cached_tokens=(int, None),
    completion_tokens=int,
    wait_s=float,
    service_s=float,
    reason=str,
)

EVENTS = {name: define_event(f"impeccable.{name}", **_FIELDS) for name in NAMES}


class Emitter:
    """Builds and emits events for one run. ``ctx`` gives ``mode``, ``run_id``, ``pair_id`` and
    ``config_hash``; ``at`` (a ``clock.now()`` dict) dates the event at the boundary it records."""

    def __init__(self, telemetry, ctx: dict):
        self.telemetry = telemetry
        self.ctx = {k: ctx[k] for k in ("mode", "run_id", "pair_id", "config_hash")}

    def emit(self, name: str, *, at: dict | None = None, task_id: str | None = None, **fields):
        if name not in EVENTS:
            raise ValueError(f"unknown event {name!r}")
        at = at if at is not None else clock.now()
        kwargs = {
            **self.ctx,
            "t_mono_ns": at["t_mono_ns"],
            "clock_domain": at["clock_domain"],
            "host": at["host"],
            "pid": at["pid"],
            **fields,
        }
        if task_id is not None:
            kwargs["task_id"] = task_id
        event = make_event(
            EVENTS[name],
            session_id=self.telemetry.session_id,
            backend="impeccable",
            event_time=at["t_wall"],
            **kwargs,
        )
        self.telemetry.emit(event)
        return event
