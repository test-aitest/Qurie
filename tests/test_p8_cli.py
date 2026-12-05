import anyio

from qurie import cli, client, mcp_server
from qurie.settings import Settings

SPEC = {"cube_g": 200, "lift_cm": 5, "per_minute": 6, "minutes": 60, "stop_at_c": 60.0, "cuts_at_c": 70.0}
RESULT = {"held": 996, "of": 1000, "stopped": 0, "missed": 4, "peak_c": 57.8, "hottest_room_c": 31.9, "hottest_peak_c": 57.8, "passed": True, "seconds": 640.0}
PREDICTION = {"peak_c": 54.2, "band_c": 2.0, "room_c": 25.0, "series": [[0.0, 25.0]]}


def state(stage: str, **extra) -> dict:
    base = {
        "stage": stage,
        "request": "Lift a 200 g weight 6 times a minute for an hour.",
        "spec": SPEC,
        "error": "",
        "arm": {"mode": "sim", "speed": 30.0},
        "test": None,
        "cert": None,
        "learn": {"progress": 1.0, "iteration": 60, "of": 60, "tests": [], "finished": True, "paused": "", "policy": "policy-x.pt", "sha256": "ab" * 32},
        "gate": {"done": 1000, "of": 1000, "result": RESULT, "prediction": PREDICTION, "sha256": "cd" * 32},
        "live": None,
        "crew": {"steps": [], "done": True},
    }
    base.update(extra)
    return base


def live_view(**extra) -> dict:
    base = {
        "phase": "run",
        "clock_s": 754.0,
        "total_s": 3600.0,
        "cycle": 75,
        "of": 360,
        "series": [],
        "shoulder_c": 41.0,
        "predicted_c": 40.6,
        "now_deg": [0.1, 0.9, 1.8, 1.5, 0.0, 1.2],
        "worst_deg": [0.2, 1.1, 2.0, 1.9, 0.1, 1.6],
        "notes": [],
        "peak_c": 41.0,
        "trip": None,
        "folded": False,
    }
    base.update(extra)
    return base


def test_learning_waits_for_the_world_test():
    testing = state("learn", gate={"done": 250, "of": 1000, "result": None, "prediction": None, "sha256": ""})
    assert not client.learned(testing)
    assert client.learned(state("ready"))
    assert "Testing it in 1,000 new worlds: 250 done" in client.describe(testing, cli.CLI_NEXT)


def test_ready_says_how_many_worlds_held_and_what_was_sealed():
    lines = client.describe(state("ready"), cli.CLI_NEXT)
    assert "Held the hour in 996 of 1,000 sim worlds. The hottest room, 31.9 °C, took the shoulder to 57.8 °C." in lines
    assert any(line.startswith("Prediction sealed before the run: shoulder peaks at 54.2 °C, ±2.0 °C") for line in lines)
    assert lines[-1] == "Next: qurie run --wait"


def test_ready_on_a_real_arm_asks_first():
    lines = client.describe(state("ready", arm={"mode": "real", "speed": 1.0}), cli.CLI_NEXT)
    assert lines[-1] == "Next: ask the person to clamp the arm and say yes, then qurie run --wait"


def test_a_failed_world_test_does_not_offer_the_run():
    failed = {**RESULT, "held": 950, "passed": False}
    lines = client.describe(state("ready", gate={"done": 1000, "of": 1000, "result": failed, "prediction": PREDICTION, "sha256": ""}), cli.CLI_NEXT)
    assert "Not ready: it needs 990 of 1,000 to hold the hour." in lines
    assert lines[-1].startswith("Next: qurie task")


def test_live_stopped_and_done_say_what_happened():
    running = client.describe(state("live", live=live_view()), cli.CLI_NEXT)
    assert "Running: 12:34 of 60:00, shoulder 41 °C (the sim said 40.6), joints within 1.8° of the sim" in running
    assert running[-1] == "Next: wait, or qurie stop"
    assert not client.ran(state("live", live=live_view()))

    paused = client.describe(state("stopped", live=live_view()), cli.CLI_NEXT)
    assert "Stopped at 12:34. The arm is holding still." in paused
    assert paused[-1] == "Next: qurie resume, or qurie fold --wait"

    trip = {"reason": "heat", "detail": "Motor 2 reached 60 °C"}
    tripped = client.describe(state("stopped", live=live_view(trip=trip)), cli.CLI_NEXT)
    assert "Stopped by itself at 12:34: Motor 2 reached 60 °C. The arm is holding still." in tripped
    assert tripped[-1] == "Next: qurie fold --wait"
    assert client.ran(state("stopped", live=live_view(trip=trip)))

    done = client.describe(state("done", live=live_view(phase="done", clock_s=3600.0, cycle=360, peak_c=54.0, folded=True)), cli.CLI_NEXT)
    assert "Finished all 60 minutes. Shoulder peaked at 54 °C, predicted 54.2 °C ±2.0 °C. Joints stayed within 2.0° of the sim. Arm folded, motors off." in done
    assert done[-1].startswith("Next: qurie task")
    assert client.ran(state("done"))


def test_run_and_fold_exist_for_the_shell_and_for_mcp(tmp_path):
    commands = set(cli.build_parser()._subparsers._group_actions[0].choices)
    assert {"run", "fold"} <= commands
    server = mcp_server.build(Settings(home=tmp_path))
    tools = {tool.name for tool in anyio.run(server.list_tools)}
    assert {"qurie_run", "qurie_fold"} <= tools
    assert "qurie_run" in mcp_server.INSTRUCTIONS


def test_a_shorter_task_is_not_called_an_hour():
    ten = {**SPEC, "minutes": 10}
    lines = client.describe(state("ready", spec=ten), cli.CLI_NEXT)
    assert "Held all 10 minutes in 996 of 1,000 sim worlds. The hottest room, 31.9 °C, took the shoulder to 57.8 °C." in lines
    failed = {**RESULT, "held": 950, "passed": False}
    lines = client.describe(state("ready", spec=ten, gate={"done": 1000, "of": 1000, "result": failed, "prediction": PREDICTION, "sha256": ""}), cli.CLI_NEXT)
    assert "Not ready: it needs 990 of 1,000 to hold all 10 minutes." in lines
    two = {**SPEC, "minutes": 120}
    assert any(line.startswith("Held all 2 hours in") for line in client.describe(state("ready", spec=two), cli.CLI_NEXT))
