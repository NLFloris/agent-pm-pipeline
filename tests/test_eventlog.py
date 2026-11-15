"""Event logs as input: XES and OCEL 2.0 written by the pipeline read back into the
same canonical traces and the same verdicts, apart from the solution list, which
neither log holds, and logs from other tools read as the standard defines them."""
import json

from agentpm.analysis.conformance import check
from agentpm.ingest.eventlog import ingest_ocel, ingest_xes
from agentpm.logbuild.ocel import PRESCRIBED, _val, build_ocel_from_traces
from agentpm.logbuild.xes import write_xes
from agentpm.model import Event, Trace
from agentpm.reference import Reference

GOLD = [{"name": "get_user_details", "requestor": "assistant"}, {"name": "cancel_reservation", "requestor": "assistant"}]


def _traces():
    # turn 0: user | turn 1: two lookups issued together | turn 2: confirmation | turn 3: change
    args = {"user_id": "u1", "reservation_id": "R9"}
    t1 = Trace("run-1", [
        Event("user_message", 0, "user", {"content": "cancel R9 & <now>\nplease\t\x1b[0m"}, sequence=0),
        Event("get_user_details", 1, "assistant", {"arguments": {"user_id": "u1"}, "error": False,
                                                   "result": "{\"user_id\": \"u1\"}", "step": 7}, sequence=1),
        Event("get_reservation_details", 1, "assistant", {"arguments": {"reservation_id": "R9"}, "note": None},
              sequence=2),
        Event("user_message", 2, "user", {"content": "yes"}, sequence=3),
        Event("cancel_reservation", 3, "assistant", {"arguments": args, "duration_ms": 12.5}, sequence=4),
    ], {"source": "tau2", "task_id": "7", "trial": 1, "reward": 1.0, "gold_actions": GOLD,
        "db_check": {"db_match": True}, "action_checks": [{"action": GOLD[1], "action_match": True}],
        "note": None, "ok": True})
    t2 = Trace("run-2", [], {"source": "tau2", "task_id": "8"})          # a run without events
    return [t1, t2]


def _shape(traces):
    return {t.case_id: [[(e.activity, e.resource) for e in s] for s in t.steps()] for t in traces}


def _norm(d):
    """A value as both logs write it: None left out, lists and dicts as JSON text."""
    return {k: _val(v) for k, v in d.items() if v is not None}


REF = Reference(required=["cancel_reservation", "get_user_details"],
                precedence=[["get_user_details", "cancel_reservation"]],
                directly_before=[["user_message", "cancel_reservation"]])


def _without_solution(outcome):
    return {k: v for k, v in outcome.items() if k not in PRESCRIBED}


def test_xes_round_trip_keeps_steps_outcome_attributes_and_verdicts(tmp_path):
    traces = _traces()
    path = tmp_path / "log.xes"
    assert write_xes(traces, str(path)) == 5
    back = ingest_xes(str(path))
    assert _shape(back) == _shape(traces)
    assert [len(s) for s in back[0].steps()] == [1, 2, 1, 1]
    original = traces[0]
    assert back[0].outcome == {k: v for k, v in _without_solution(original.outcome).items() if v is not None}
    assert "gold_actions" not in path.read_text(encoding="utf-8")   # the log holds how the run went, not the solution
    for a, b in zip(original.ordered(), back[0].ordered()):
        expect = _norm(a.attributes)
        if "content" in expect:
            expect["content"] = expect["content"].replace("\x1b", "\\u001b")
        assert _norm(b.attributes) == expect
    assert back[0].ordered()[1].attributes["step"] == 7           # the source's own "step", escaped and back
    assert [check(t, REF).__dict__ for t in back] == [check(t, REF).__dict__ for t in traces]
    again = tmp_path / "again.xes"
    write_xes(back, str(again))
    assert again.read_bytes() == path.read_bytes()                # the second round trip changes nothing


def test_xes_file_is_well_formed_and_declares_the_standard(tmp_path):
    import xml.etree.ElementTree as ET
    path = tmp_path / "log.xes"
    write_xes(_traces(), str(path))
    root = ET.parse(path).getroot()
    assert root.tag == "{http://www.xes-standard.org/}log"
    assert root.get("xes.version") == "1.0" and root.get("xes.features") == "nested-attributes"
    text = path.read_text(encoding="utf-8")
    assert "@@index" not in text and "&#10;" in text and "\\u001b" in text


def test_ocel_round_trip_keeps_steps_outcome_and_verdicts_and_rebuilds_the_same_log(tmp_path):
    traces = _traces()
    ocel = build_ocel_from_traces(traces)
    path = tmp_path / "log.ocel.json"
    path.write_text(json.dumps(ocel, indent=1, sort_keys=True), encoding="utf-8")
    back = ingest_ocel(str(path))
    assert _shape(back) == _shape(traces)
    assert back[0].outcome == _without_solution(traces[0].outcome)   # OCEL keeps null
    assert "gold_actions" not in path.read_text(encoding="utf-8")
    for a, b in zip(traces[0].ordered(), back[0].ordered()):
        assert {k: _val(v) for k, v in b.attributes.items()} == {k: _val(v) for k, v in a.attributes.items()}
    assert [check(t, REF).__dict__ for t in back] == [check(t, REF).__dict__ for t in traces]
    assert build_ocel_from_traces(back) == ocel


def test_xes_and_ocel_give_the_same_traces(tmp_path):
    traces = _traces()
    write_xes(traces, str(tmp_path / "log.xes"))
    (tmp_path / "log.ocel.json").write_text(json.dumps(build_ocel_from_traces(traces)), encoding="utf-8")
    via_xes, via_ocel = ingest_xes(str(tmp_path / "log.xes")), ingest_ocel(str(tmp_path / "log.ocel.json"))
    assert _shape(via_xes) == _shape(via_ocel)
    assert [[e.timestamp for e in t.ordered()] for t in via_xes] == [[e.timestamp for e in t.ordered()] for t in via_ocel]


FOREIGN = """<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1.0">
  <global scope="event"><string key="org:resource" value="clerk"/></global>
  <trace>
    <string key="concept:name" value="case 1"/>
    <event><string key="concept:name" value="a"/><date key="time:timestamp" value="2024-05-01T10:00:00Z"/>
      <string key="lifecycle:transition" value="start"/></event>
    <event><string key="concept:name" value="a"/><date key="time:timestamp" value="2024-05-01T10:00:00Z"/>
      <string key="lifecycle:transition" value="complete"/></event>
    <event><string key="concept:name" value="b"/><date key="time:timestamp" value="2024-05-01T12:05:00.1234567+02:00"/>
      <string key="org:resource" value="manager"/></event>
    <event><string key="concept:name" value="c"/><date key="time:timestamp" value="2024-05-01T12:05:00.1234567+02:00"/></event>
  </trace>
  <trace>
    <string key="concept:name" value="case 2"/>
    <event><string key="concept:name" value="x"/><date key="time:timestamp" value="2024-05-02T10:00:00"/></event>
    <event><string key="concept:name" value="y"/><date key="time:timestamp" value="2024-05-02T09:00:00"/></event>
  </trace>
</log>
"""


def test_foreign_xes_without_namespace_or_step_attribute(tmp_path):
    path = tmp_path / "foreign.xes"
    path.write_text(FOREIGN, encoding="utf-8")
    notes = []
    t1, t2 = ingest_xes(str(path), notes=notes)
    # only the complete transition of a; b and c share a time and become one step; the global fills in a resource
    assert [[(e.activity, e.resource) for e in s] for s in t1.steps()] == [[("a", "clerk")], [("b", "manager"), ("c", "clerk")]]
    # the times decrease in file order: the file order is kept, every event its own step
    assert [e.activity for e in t2.ordered()] == ["x", "y"] and len(t2.steps()) == 2
    text = " ".join(notes)
    assert "lifecycle" in text and "assumption" in text and "decrease" in text
