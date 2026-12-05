import re
from pathlib import Path

import anyio
import yaml

from qurie import cli, mcp_server
from qurie.settings import Settings

SKILL = Path(__file__).resolve().parents[1] / "skills" / "qurie" / "SKILL.md"


def parts() -> tuple[dict, str]:
    text = SKILL.read_text()
    found = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    assert found, "SKILL.md needs a front matter block"
    return yaml.safe_load(found.group(1)), found.group(2)


def test_front_matter_has_a_name_and_a_short_description():
    meta, _ = parts()
    assert meta["name"] == "qurie"
    assert 50 <= len(meta["description"]) <= 1024


def test_every_command_in_the_skill_exists():
    _, body = parts()
    commands = set(cli.build_parser()._subparsers._group_actions[0].choices)
    used = set(re.findall(r"`qurie ([a-z]+)", body))
    assert used, "the skill should show the commands"
    assert used <= commands, used - commands


def test_every_mcp_tool_in_the_skill_exists(tmp_path):
    _, body = parts()
    server = mcp_server.build(Settings(home=tmp_path))
    tools = {tool.name for tool in anyio.run(server.list_tools)}
    used = set(re.findall(r"\bqurie_[a-z_]+", body))
    assert used and used <= tools, used - tools


def test_the_skill_keeps_the_real_arm_rule():
    _, body = parts()
    assert "yes" in body and "clamped" in body
