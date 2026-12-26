"""Data-only checks for lifecycle ownership and failure cleanup."""

import pytest

from lightstream.core.engine.lifecycle import LifecycleBindings, TileContext
from lightstream.core.geometry import Box, Sides


pytestmark = pytest.mark.cpu_safe


class Participant:
    def __init__(self, name, events, fail=None):
        self.name = name
        self.events = events
        self.fail = fail

    def _record(self, event, *args):
        self.events.append((self.name, event, args))
        if self.fail == event:
            raise ValueError(f"{self.name} {event}")

    def begin_image(self, plan):
        self._record("begin_image", plan)

    def end_image(self, plan):
        self._record("end_image", plan)

    def begin_pass(self, plan, phase):
        self._record("begin_pass", plan, phase)

    def end_pass(self, plan, phase):
        self._record("end_pass", plan, phase)

    def begin_tile(self, context):
        self._record("begin_tile", context)

    def end_tile(self, context):
        self._record("end_tile", context)


def test_delayed_replay_shares_context_and_snapshots_box():
    events = []
    bindings = LifecycleBindings(iter([Participant("a", events), Participant("b", events)]))
    plan = object()
    box = Box(1, 2, 3, 4, Sides(True, False, True, False))
    with bindings.image(plan):
        with bindings.pass_(plan, "forward"):
            context = TileContext(plan, "forward", 0, box)
            with bindings.tile(context):
                box.x = 99
                box.sides = Sides(False, False, False, False)
        with bindings.pass_(plan, "backward"):
            replay = TileContext(plan, "backward", context.index, context.input_box)
            with bindings.tile(replay):
                pass
    assert context.input_box.x == 3
    assert context.input_box.sides.left
    assert replay.input_box.x == 3
    assert replay.input_box.sides.left
    assert replay.plan is context.plan is plan
    assert replay.index == context.index == 0
    assert context.phase == "forward"
    assert replay.phase == "backward"
    assert all(events[index][2][0] is context for index in (4, 5, 6, 7))
    assert all(events[index][2][0] is replay for index in (12, 13, 14, 15))
    assert [(name, event) for name, event, _ in events] == [
        ("a", "begin_image"), ("b", "begin_image"),
        ("a", "begin_pass"), ("b", "begin_pass"),
        ("a", "begin_tile"), ("b", "begin_tile"),
        ("b", "end_tile"), ("a", "end_tile"),
        ("b", "end_pass"), ("a", "end_pass"),
        ("a", "begin_pass"), ("b", "begin_pass"),
        ("a", "begin_tile"), ("b", "begin_tile"),
        ("b", "end_tile"), ("a", "end_tile"),
        ("b", "end_pass"), ("a", "end_pass"),
        ("b", "end_image"), ("a", "end_image"),
    ]


def test_rejected_start_unwinds_only_started_participants():
    events = []
    bindings = LifecycleBindings([Participant("a", events), Participant("b", events, "begin_tile")])
    with pytest.raises(ValueError, match="b begin_tile"):
        with bindings.tile(object()):
            pytest.fail("rejected start entered the scope")
    assert [(name, event) for name, event, _ in events] == [
        ("a", "begin_tile"), ("b", "begin_tile"), ("a", "end_tile")
    ]


def test_nested_failure_preserves_primary_and_runs_all_cleanup():
    events = []
    bindings = LifecycleBindings([Participant("a", events, "end_image"), Participant("b", events, "end_tile")])
    with pytest.raises(RuntimeError, match="primary"):
        with bindings.image(object()):
            with bindings.tile(object()):
                raise RuntimeError("primary")
    assert [(name, event) for name, event, _ in events][-4:] == [
        ("b", "end_tile"), ("a", "end_tile"), ("b", "end_image"), ("a", "end_image")
    ]


def test_cleanup_failure_does_not_skip_other_cleanup():
    events = []
    bindings = LifecycleBindings([Participant("a", events), Participant("b", events, "end_tile")])
    with pytest.raises(ValueError, match="b end_tile"):
        with bindings.tile(object()):
            pass
    assert [(name, event) for name, event, _ in events][-2:] == [("b", "end_tile"), ("a", "end_tile")]


def test_rebinding_and_native_objects_have_no_callbacks():
    events = []
    participant = Participant("a", events)
    old = LifecycleBindings([object(), participant])
    new = LifecycleBindings([object()])
    with new.image(object()):
        pass
    assert events == []
    with old.image(object()):
        pass
    assert [event for _, event, _ in events] == ["begin_image", "end_image"]


def test_successful_inference_orders_all_scopes():
    events = []
    plan = object()
    context = TileContext(plan, "forward", 0, Box(0, 2, 0, 2, None))
    bindings = LifecycleBindings([Participant("a", events), Participant("b", events)])
    with bindings.image(plan):
        with bindings.pass_(plan, "forward"):
            with bindings.tile(context):
                pass
    assert [(name, event) for name, event, _ in events] == [
        ("a", "begin_image"), ("b", "begin_image"),
        ("a", "begin_pass"), ("b", "begin_pass"),
        ("a", "begin_tile"), ("b", "begin_tile"),
        ("b", "end_tile"), ("a", "end_tile"),
        ("b", "end_pass"), ("a", "end_pass"),
        ("b", "end_image"), ("a", "end_image"),
    ]


def test_end_only_participants_unwind_only_when_reached():
    events = []

    class EndOnly:
        def __init__(self, name):
            self.name = name

        def end_tile(self, context):
            events.append((self.name, "end_tile"))

    class Reject:
        def begin_tile(self, context):
            events.append(("reject", "begin_tile"))
            raise ValueError("rejected")

    bindings = LifecycleBindings([EndOnly("a"), EndOnly("b")])
    with bindings.tile(object()):
        pass
    assert events == [("b", "end_tile"), ("a", "end_tile")]
    events.clear()
    bindings = LifecycleBindings([EndOnly("a"), Reject(), EndOnly("unreached")])
    with pytest.raises(ValueError, match="rejected"):
        with bindings.tile(object()):
            pytest.fail("rejected start entered the scope")
    assert events == [("reject", "begin_tile"), ("a", "end_tile")]


def test_hostile_cleanup_reporting_preserves_primary_and_continues_unwind():
    events = []

    class HostilePrimary(Exception):
        def add_note(self, note):
            raise RuntimeError("hostile add_note")

    class HostileCleanup(Exception):
        def __repr__(self):
            raise RuntimeError("hostile repr")

    class FailingEnd:
        def end_tile(self, context):
            events.append("failing end")
            raise HostileCleanup()

    class FinalEnd:
        def end_tile(self, context):
            events.append("final end")

    primary = HostilePrimary()
    bindings = LifecycleBindings([FinalEnd(), FailingEnd()])
    with pytest.raises(HostilePrimary) as caught:
        with bindings.tile(object()):
            raise primary
    assert caught.value is primary
    assert events == ["failing end", "final end"]

    class NormalCleanup(Exception):
        pass

    class OtherFailingEnd:
        def end_tile(self, context):
            events.append("other failing end")
            raise NormalCleanup()

    # Exercise a hostile add_note separately from hostile exception formatting.
    events.clear()
    bindings = LifecycleBindings([FinalEnd(), OtherFailingEnd()])
    with pytest.raises(HostilePrimary) as caught:
        with bindings.tile(object()):
            raise primary
    assert caught.value is primary
    assert events == ["other failing end", "final end"]

    # The first cleanup exception is retained even if noting the next one fails.
    events.clear()
    bindings = LifecycleBindings([FinalEnd(), OtherFailingEnd(), FailingEnd()])
    with pytest.raises(HostileCleanup):
        with bindings.tile(object()):
            pass
    assert events == ["failing end", "other failing end", "final end"]
