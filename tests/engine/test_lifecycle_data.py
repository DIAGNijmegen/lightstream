"""Data-only checks for lifecycle ownership and failure cleanup."""

import pytest

from lightstream.core.engine.lifecycle import LifecycleBindings, TileContext
from lightstream.core.geometry import Box, Sides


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
            with bindings.tile(TileContext(plan, "backward", 0, box)):
                pass
    assert context.input_box.x == 3
    assert context.input_box.sides.left
    assert events[4][2][0] is events[5][2][0] is context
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
