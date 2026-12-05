import stat
from pathlib import Path

import pytest

from qurie.crew import agent, reader

CUTS_AT_C = 70.0
UNUSUAL = "Keep raising a quarter-kilo can, ten goes each minute, through a two hour shift."


def fake_cli(folder: Path, name: str, body: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / name
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    return folder


def test_finds_the_first_agent_on_path(bin_dir):
    fake_cli(bin_dir, "codex", "exit 0")
    fake_cli(bin_dir, "gemini", "exit 0")
    found = agent.find("auto")
    assert found is not None and found.name == "codex"
    assert agent.find("gemini").name == "gemini"
    assert agent.find("claude") is None
    assert agent.find("none") is None


def test_reads_a_spec_from_a_claude_reply(bin_dir):
    fake_cli(bin_dir, "claude", """echo 'Here is the task.'\necho '{"weight_g": 250, "lifts_per_minute": 10, "minutes": 120}'""")
    spec = agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C)
    assert spec.cube_kg == pytest.approx(0.25)
    assert spec.cycle_s == pytest.approx(6.0)
    assert spec.minutes == pytest.approx(120.0)
    assert spec.stop_at_c == pytest.approx(CUTS_AT_C - reader.STOP_MARGIN_C)


def test_reads_the_last_message_file_from_codex(bin_dir):
    body = """out=''
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift; fi
  shift
done
echo 'thinking...'
printf '{"weight_g": 180, "lifts_per_minute": 4, "minutes": 30}' > "$out"
"""
    fake_cli(bin_dir, "codex", body)
    spec = agent.read_spec(agent.find("codex"), UNUSUAL, CUTS_AT_C)
    assert spec.cube_kg == pytest.approx(0.18)
    assert spec.cycle_s == pytest.approx(15.0)
    assert spec.minutes == pytest.approx(30.0)


def test_the_request_reaches_the_agent(bin_dir, tmp_path):
    seen = tmp_path / "seen.txt"
    fake_cli(bin_dir, "gemini", f"""printf '%s\\n' "$@" > {seen}\necho '{{"weight_g": 200, "lifts_per_minute": 6, "minutes": 60}}'""")
    agent.read_spec(agent.find("gemini"), UNUSUAL, CUTS_AT_C)
    assert UNUSUAL in seen.read_text()


def test_missing_values_are_named(bin_dir):
    fake_cli(bin_dir, "claude", """echo '{"weight_g": 250, "lifts_per_minute": null, "minutes": null}'""")
    with pytest.raises(reader.NotUnderstood) as caught:
        agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C)
    assert "how often" in str(caught.value) and "how long" in str(caught.value)


@pytest.mark.parametrize("reply", ['{"weight_g": 50000, "lifts_per_minute": 6, "minutes": 60}', '{"weight_g": 200, "lifts_per_minute": -3, "minutes": 60}', '{"weight_g": "heavy", "lifts_per_minute": 6, "minutes": 60}'])
def test_values_out_of_range_are_refused(bin_dir, reply):
    fake_cli(bin_dir, "claude", f"echo '{reply}'")
    with pytest.raises(reader.NotUnderstood):
        agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C)


def test_a_reply_without_json_is_refused(bin_dir):
    fake_cli(bin_dir, "claude", "echo 'I am not sure what you mean.'")
    with pytest.raises(reader.NotUnderstood):
        agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C)


def test_a_failing_agent_is_reported(bin_dir):
    fake_cli(bin_dir, "claude", "echo 'not logged in' >&2\nexit 3")
    with pytest.raises(reader.NotUnderstood) as caught:
        agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C)
    assert "claude" in str(caught.value)


def test_a_slow_agent_times_out(bin_dir):
    fake_cli(bin_dir, "claude", "sleep 5\necho '{}'")
    with pytest.raises(reader.NotUnderstood) as caught:
        agent.read_spec(agent.find("claude"), UNUSUAL, CUTS_AT_C, timeout_s=0.5)
    assert "did not answer" in str(caught.value)



def test_a_failing_agent_shows_the_error_line_not_the_stack(bin_dir):
    body = """cat >&2 <<'OUT'
Error authenticating: IneligibleTierError: This client is no longer supported
  ineligibleTiers: [
    { reasonCode: 'UNSUPPORTED' }
  ]
    at handle (node:internal/process/task_queues:103:5)
    at process.processTicksAndRejections (node:internal/process/task_queues:103:5)
OUT
exit 1"""
    fake_cli(bin_dir, "gemini", body)
    with pytest.raises(reader.NotUnderstood) as caught:
        agent.read_spec(agent.find("gemini"), UNUSUAL, CUTS_AT_C)
    assert "This client is no longer supported" in str(caught.value)
