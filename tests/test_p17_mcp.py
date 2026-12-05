import anyio
from test_p9_mcp import call, text_of
from test_p17_brain import cert, spec

from qurie import cli, client
from qurie.brain import memory, notes, pages
from qurie.mcp_server import MCP_NEXT

DAY = "2026-12-04"
PAUSE = "3 tests in a row did not get better, 12 of 64 held the hour"
READY = {
    "state": "ready",
    "by": "Gemini",
    "model": "gemini-4-carbon",
    "tests": 4,
    "past": 1,
    "checked": False,
    "labels": ["Small tests at 30–60%", "Shoulder lift heat calibration, 4.1 K/W", "Dec 2, held 998 of 1,000 sim worlds"],
    "cause": [{"text": "The shoulder reaches 60 °C near 40 minutes.", "sources": ["jobs/2026-12-04-aaaa", "joints/sim-arm/shoulder_lift"], "cites": [1, 2]}],
    "why": [{"text": "Five a minute held before on this arm.", "sources": ["fixes/2026-12-02-bbbb"], "cites": [3]}],
    "differences": ["5 lifts a minute instead of 6", "300 in the hour instead of 360"],
    "was": {"weight_g": 300.0, "per_minute": 6.0, "minutes": 60.0},
    "change": {"weight_g": 300.0, "per_minute": 5.0, "minutes": 60.0},
    "job": "jobs/2026-12-04-aaaa",
    "finding": "findings/2026-12-04-aaaa",
    "fix": "fixes/2026-12-04-aaaa",
}


def paused_state(advice=None, busy=False) -> dict:
    return {
        "stage": "learn",
        "request": "Lift 300 g 6 times a minute for an hour.",
        "spec": {"cube_g": 300, "per_minute": 6.0, "minutes": 60.0, "stop_at_c": 60.0, "cuts_at_c": 70.0},
        "error": "",
        "limit": None,
        "test": None,
        "cert": None,
        "learn": {"progress": 0.6, "iteration": 36, "of": 60, "tests": [{"at": 0.6, "held": 12, "of": 64}], "finished": False, "paused": PAUSE},
        "gate": {},
        "live": None,
        "arm": {"mode": "sim"},
        "advice": advice,
        "busy": busy,
    }


def failed_state(advice=None) -> dict:
    state = paused_state(advice)
    state["stage"] = "ready"
    state["learn"] = {**state["learn"], "finished": True, "paused": "", "progress": 1.0}
    state["gate"] = {"of": 1000, "done": 1000, "result": {"held": 912, "of": 1000, "passed": False, "hottest_room_c": 32.0, "hottest_peak_c": 61.0}}
    return state


def test_a_ready_fix_reads_like_the_screen_with_numbered_sources():
    lines = client.describe(paused_state(READY), MCP_NEXT)
    text = "\n".join(lines)
    assert "Suggested by Gemini, from 4 small tests and 1 past fix on this arm" in lines
    assert "The shoulder reaches 60 °C near 40 minutes. [1][2]" in lines
    assert "Five a minute held before on this arm. [3]" in lines
    assert "Try instead: 5 lifts a minute instead of 6; 300 in the hour instead of 360" in lines
    assert lines[lines.index("[1] Small tests at 30–60%") + 1] == "[2] Shoulder lift heat calibration, 4.1 K/W"
    assert lines[-1] == "Next: qurie_try_fix, or qurie_resume"
    assert "jobs/" not in text and "fixes/" not in text and "joints/" not in text


def test_a_failed_check_offers_the_fix_or_a_new_task():
    advice = {**READY, "checked": True, "past": 0}
    lines = client.describe(failed_state(advice), MCP_NEXT)
    assert "Suggested by Gemini, from 4 small tests and the 1,000-world check" in lines
    assert lines[-1] == f"Next: qurie_try_fix, or {MCP_NEXT['task']}"
    assert any(line.startswith("Not ready:") for line in lines)


def test_while_the_fix_is_being_written_it_says_so_and_waits():
    lines = client.describe(paused_state({"state": "thinking", "by": "Gemini"}), MCP_NEXT)
    assert "Gemini is looking at why it stalled and what to change." in lines
    assert lines[-1] == "Next: wait for the fix, or qurie_resume"


def test_no_fix_says_why_and_keeps_the_way_forward():
    advice = {"state": "none", "by": "Gemini", "reason": "The model gave no cause it could back with evidence"}
    lines = client.describe(paused_state(advice), MCP_NEXT)
    assert "No fix from Gemini: The model gave no cause it could back with evidence" in lines
    assert lines[-1] == "Next: qurie_resume"


def test_without_advice_the_lines_are_as_before():
    lines = client.describe(paused_state(None), MCP_NEXT)
    assert lines[-2:] == [f"Paused: {PAUSE}", "Next: qurie_resume"]


def test_waiting_for_learning_returns_only_once_the_fix_is_settled():
    assert not client.learned(paused_state(None, busy=True))
    assert not client.learned(paused_state({"state": "thinking", "by": "Gemini"}))
    assert client.learned(paused_state(READY))
    assert client.learned(paused_state(None))
    assert client.learned({**paused_state(None, busy=True), "error": "Something broke"})
    assert client.learned(failed_state(READY))
    assert not client.learned({**failed_state(None), "busy": True})


def remembered(tmp_path) -> pages.Brain:
    brain = pages.Brain(tmp_path / "brain")
    robot = notes.ROBOTS["sim"]
    notes.heat(brain, robot, cert(), "aaaa", DAY)
    small = {"at": 0.6, "held": 12, "of": 64, "stopped": 44, "missed": 8, "peak_c": 61.0, "stop_minutes": 41.0}
    stalled = notes.job(brain, robot, spec(300.0, 6.0, 60.0), "aaaa", DAY, "paused", tests=[small])
    found = notes.finding(brain, stalled, "joints/sim-arm/shoulder_lift", ["The shoulder stops it near 41 min (jobs/2026-12-04-aaaa)."], "Gemini", DAY)
    fixed = notes.fix(brain, found, notes.numbers(spec(300.0, 6.0, 60.0)), {"weight_g": 300.0, "per_minute": 5.0, "minutes": 60.0}, [], "Gemini", DAY)
    proof = notes.job(brain, robot, spec(300.0, 5.0, 60.0), "bbbb", DAY, "passed", gate={"held": 998, "of": 1000, "stopped": 0, "peak_c": 54.5}, fix=fixed)
    notes.settle(brain, fixed, proof, held=True, day=DAY)
    notes.job(brain, notes.ROBOTS["real"], spec(200.0, 6.0, 60.0), "cccc", DAY, "paused", tests=[small])
    return brain


def test_memory_tells_what_qurie_knows_about_this_arm_in_words(tmp_path):
    lines = memory.lines(remembered(tmp_path), notes.ROBOTS["sim"])
    text = "\n".join(lines)
    assert lines[0] == "What Qurie remembers about the sim arm"
    assert "Shoulder lift: 4.1 K/W, 38 J/K (Dec 4, heat calibration)" in lines
    assert "Elbow flex: 3.2 K/W, 31 J/K (Dec 4, heat calibration)" in lines
    assert "300 g, 6 a minute, 60 min: paused, 12 of 64 held in the last small test (Dec 4, job)" in lines
    assert "300 g, 5 a minute, 60 min: passed, 998 of 1,000 held in the 1,000-world check (Dec 4, job)" in lines
    assert "5 lifts a minute instead of 6, 300 in the hour instead of 360: held (Dec 4, fix by Gemini)" in lines
    assert "200 g" not in text
    for folder in ("jobs/", "joints/", "fixes/", "findings/", "robots/", "tasks/"):
        assert folder not in text


def test_memory_of_a_new_arm_says_where_it_starts(tmp_path):
    lines = memory.lines(pages.Brain(tmp_path / "brain"), notes.ROBOTS["real"])
    assert lines == ["Qurie remembers nothing about your arm yet. It starts with the first heat calibration."]


def test_memory_reads_a_thousand_pages_quickly(tmp_path):
    import time

    brain = remembered(tmp_path)
    for n in range(1000):
        notes.job(brain, notes.ROBOTS["sim"], spec(300.0, 6.0, 60.0), f"j{n:04d}", DAY, "learning")
    started = time.perf_counter()
    lines = memory.lines(brain, notes.ROBOTS["sim"])
    assert time.perf_counter() - started < 1.0
    assert len(lines) < 40


def test_qurie_brain_prints_how_to_open_the_memory_in_gbrain(settings, capsys, monkeypatch):
    monkeypatch.setenv("QURIE_HOME", str(settings.home))
    assert cli.main(["brain"]) == 0
    out = capsys.readouterr().out
    assert str(settings.home / "brain") in out
    assert "~/.gbrain/schema-packs/qurie/pack.yaml" in out
    assert "gbrain schema use qurie" in out
    assert f"gbrain sources add qurie --path {settings.home / 'brain'}" in out
    assert "gbrain sync --source qurie" in out


def test_the_memory_and_try_fix_tools_are_listed_and_memory_works(running):
    names, result = anyio.run(call, running, "qurie_memory")
    assert {"qurie_memory", "qurie_try_fix"} <= names
    assert not result.is_error, text_of(result)
    assert "Qurie remembers nothing about the sim arm yet" in text_of(result)


def test_try_fix_without_a_fix_is_a_tool_error(running):
    _, result = anyio.run(call, running, "qurie_try_fix")
    assert result.is_error
    assert "There is no fix to try" in text_of(result)
