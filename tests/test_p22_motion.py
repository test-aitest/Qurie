import json
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
from conftest import TASK
from fastapi.testclient import TestClient
from test_p9_agent import fake_cli

from qurie import cli, client, mcp_server
from qurie.crew import agent, motion, video
from qurie.learn import cloud
from qurie.robots import store
from qurie.server import session as module
from qurie.server.app import create_app
from qurie.server.hub import Hub
from qurie.server.session import Session
from qurie.settings import Settings
from qurie.sim import task
from qurie.sim.worlds import Worlds

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg is not installed")
SWING = task.Swing(60.0, 30.0, -30.0, 3.0)
VIDEO_TASK = "Do a motion like this video with the 200 g weight"


def make_video(folder: Path, period_s: float = 2.0, seconds: float = 6.0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "swing.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:s=160x120:r=20:d={seconds:g}",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=40x20:r=20:d={seconds:g}",
            "-filter_complex",
            f"[0][1]overlay=x=60:y='50+40*sin(2*PI*t/{period_s:g})'",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-t",
            f"{seconds:g}",
            str(out),
        ],
        check=True,
    )
    return out


def reply(kind: str = "swing", **values) -> str:
    motion_values = {"shoulder_deg": 50, "elbow_deg": 10, "wrist_deg": -20, "every_s": 2.5} if kind == "swing" else {"reach_cm": 24, "height_cm": 2, "lift_cm": 12, "wrist_deg": 30}
    motion_values.update(values)
    return json.dumps({"kind": kind, "motion": motion_values, "why": {key: f"Seen for {key}." for key in motion_values}, "how": "Our arm swings from the shoulder."})


def test_a_lift_motion_maps_centimetres_and_degrees_onto_the_action_units():
    spec = task.Spec()
    fixed = task.Motion(26.0, 4.0, 8.0, float(np.degrees(0.5)))
    np.testing.assert_allclose(fixed.units(False), [0.5, 0.5, 0.5, 0.5])
    choice = task.Choice.from_action(np.zeros(6), motion=fixed)
    assert choice.describe()["reach_mm"] == [260.0, 40.0] and choice.describe()["lift_cm"] == 8.0
    carry = task.Motion(24.0, 18.0, 9.0, float(np.degrees(1.15)))
    np.testing.assert_allclose(carry.units(True), [0.5, 0.5, 0.5, 0.5])
    assert task.motion_bounds(True)["lift_cm"] == pytest.approx((6.0, 12.0))
    assert task.Motion(24.0, 1.6, 10.0, 28.6).check(spec).view() == {"kind": "lift", "reach_cm": 24.0, "height_cm": 1.6, "lift_cm": 10.0, "wrist_deg": 28.6}


@pytest.mark.parametrize(
    ("made", "said"),
    [
        (task.Motion(40.0, 1.6, 10.0, 28.6), "The reach is 40 cm, outside 16.0 cm to 36.0 cm"),
        (task.Motion(24.0, 1.6, 5.0, 28.6), "The lift is 5 cm, less than the 10 cm the task asks for"),
        (task.Motion(36.0, 8.0, 14.0, 6.0), "The arm cannot reach"),
        (task.Motion(24.0, True, 10.0, 28.6), "The grab height is not a number"),
        (task.Swing(80.0, 30.0, -30.0, 3.0), "The shoulder swing is 80°, outside 10.0° to 70.0°"),
        (task.Swing(60.0, 30.0, -30.0, 1.2), "needs at least 1.7 s per lift"),
        (task.Swing(15.0, 0.0, 0.0, 3.0), "less than the 10 cm the task asks for"),
    ],
)
def test_motions_outside_the_ranges_or_under_the_lift_are_refused(made, said):
    with pytest.raises(task.MotionRefused, match=said):
        made.check(task.Spec())


def test_a_swing_that_points_the_gripper_into_the_desk_is_refused():
    with pytest.raises(motion.NoMotion, match="under 12 cm above the desk"):
        motion.validate(task.Spec(cycle_s=3.0), task.Swing(60.0, 30.0, 60.0, 3.0))


def test_a_fixed_lift_keeps_reach_lift_and_wrist_while_speed_and_rest_still_vary():
    fixed = task.Motion(24.0, 1.6, 12.0, 20.0)
    spec = task.Spec(cube_kg=0.2, motion=fixed)
    worlds = Worlds([task.World(cube_kg=0.2)] * 4, spec, threads=2)
    worlds.reset()
    result = worlds.step(np.random.default_rng(4).uniform(-1, 1, (4, 6)))
    worlds.close()
    described = [choice.describe() for choice in worlds.choices]
    assert {(tuple(d["reach_mm"]), d["lift_cm"], d["wrist_deg"]) for d in described} == {((240.0, 16.0), 12.0, 20.0)}
    assert len({d["speed_rad_s"] for d in described}) == 4 and len({d["rest"] for d in described}) == 4
    assert result.lifted.all()


def test_without_a_fixed_motion_the_policy_still_picks_all_six_values():
    actions = np.random.default_rng(1).uniform(-1, 1, (3, 6))
    assert [task.Choice.from_action(a) for a in actions] == [task.Choice.from_action(a, motion=None) for a in actions]
    assert len({task.Choice.from_action(a).lift for a in actions}) == 3
    np.testing.assert_array_equal(task.baseline(task.Spec(carry=True), actions), task.CARRY_X[0] + (task.CARRY_X[1] - task.CARRY_X[0]) * (actions[:, 0] + 1) / 2)


def test_a_fixed_swing_keeps_its_start_and_far_poses_while_the_timing_follows_speed_and_rest():
    spec = task.fixed(task.Spec(cube_kg=0.2, minutes=1.0), SWING)
    assert spec.carry and spec.cycle_s == 3.0
    start, far = SWING.poses()
    np.testing.assert_allclose(far - start, np.radians([0.0, 60.0, 30.0, -30.0, 0.0, 0.0]))
    worlds = Worlds([task.World(cube_kg=0.2)] * 3, spec, threads=2)
    worlds.reset()
    actions = np.array([[0.3, -0.2, 0.9, 1.0, 1.0, -0.4], [-0.7, 0.1, -0.5, -1.0, -1.0, 0.8], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    result = worlds.step(actions)
    controls = worlds.control[:, :, :6]
    worlds.close()
    for path in controls:
        np.testing.assert_allclose(path[0], start, atol=1e-9)
        np.testing.assert_allclose(path[np.argmax(path[:, 1])], far, atol=1e-9)
        np.testing.assert_allclose(path[-1], start, atol=1e-9)
    moving = [int(np.sum(np.any(np.abs(path - start) > 1e-6, axis=1))) for path in controls]
    assert moving[0] < moving[2] < moving[1]
    assert result.lifted.all()


def test_a_swing_follows_the_heat_lab_one_minus_cosine_profile():
    spec = task.fixed(task.Spec(cube_kg=0.2), SWING)
    layout = task.build(carry=True)
    ctrl, _, marks = task.plan_cycle(layout, task.Choice.from_action(np.zeros(6), True, SWING), spec, np.array(task.UPRIGHT))
    start, far = SWING.poses()
    moving = np.flatnonzero(np.abs(ctrl[:, 1] - start[1]) > 1e-9)
    span = ctrl[moving[0] - 1 : moving[-1] + 2, 1]
    t = np.linspace(0.0, 1.0, len(span))
    expected = start[1] + (far[1] - start[1]) * (1 - np.cos(2 * np.pi * t)) / 2
    assert np.max(np.abs(span - expected)) < 0.02
    assert marks["grasp"] < marks["top"] < marks["end"]


def test_a_hot_shoulder_misses_the_swing_back_up():
    spec = task.fixed(task.Spec(cube_kg=0.2, minutes=10.0, stop_at_c=200.0), SWING)
    worlds = Worlds([task.World(cube_kg=0.2)], spec, threads=1)
    worlds.reset()
    lifted = [bool(worlds.step(np.array([[0, 0, 0, 1.0, 1.0, 0]])).lifted[0]) for _ in range(spec.cycles)]
    worlds.close()
    assert all(lifted[:20]) and not all(lifted)


def test_gpu_worlds_match_cpu_worlds_for_a_swing():
    pytest.importorskip("mujoco_warp")
    from qurie.sim.gpu import GpuWorlds
    from qurie.sim.worlds import Ranges, sample_worlds

    spec = task.fixed(task.Spec(cube_kg=0.2, minutes=1.0), SWING)
    worlds = sample_worlds(np.random.default_rng(3), 3, Ranges(), spec)
    cpu = Worlds(worlds, spec, threads=3)
    gpu = GpuWorlds(worlds, spec, device="cpu")
    cpu.reset()
    gpu.reset()
    rng = np.random.default_rng(1)
    for _ in range(2):
        actions = rng.uniform(-1, 1, (3, 6))
        want, got = cpu.step(actions), gpu.step(actions)
        np.testing.assert_array_equal(got.lifted, want.lifted)
        np.testing.assert_allclose(got.temps_c, want.temps_c, atol=0.01)
        np.testing.assert_allclose(got.reward, want.reward, atol=2e-3)
    cpu.close()


@pytest.mark.parametrize("fixed", [task.Motion(24.0, 1.6, 12.0, 20.0), SWING])
def test_the_fixed_motion_round_trips_through_spec_json_and_the_cloud_box(fixed):
    spec = task.fixed(task.Spec(cube_kg=0.25, minutes=30.0), fixed)
    assert task.Spec(**json.loads(json.dumps(asdict(spec)))) == spec
    wired = cloud.wire_spec(spec)
    assert wired["motion"]["kind"] == fixed.kind
    assert task.Spec(**json.loads(json.dumps(wired))) == spec
    assert "motion" not in cloud.wire_spec(task.Spec())
    assert task.Spec(**{**asdict(task.Spec()), "motion": {"reach_cm": 24.0, "height_cm": 1.6, "lift_cm": 10.0, "wrist_deg": 28.6}}).motion.kind == "lift"


@pytest.mark.parametrize(
    ("spec", "kind", "want"),
    [
        (task.Spec(), "lift", {"kind": "lift", "reach_cm": 24.0, "height_cm": 1.6, "lift_cm": 10.0, "wrist_deg": 28.6}),
        (task.Spec(carry=True), "lift", {"kind": "lift", "reach_cm": 24.0, "height_cm": 18.0, "lift_cm": 10.0, "wrist_deg": 65.8}),
        (task.Spec(cycle_s=3.0), "swing", {"kind": "swing", "shoulder_deg": 60.0, "elbow_deg": 30.0, "wrist_deg": -30.0, "every_s": 3.0}),
    ],
)
def test_with_no_agent_the_proposal_is_a_default_that_lifts_in_the_sim(spec, kind, want):
    proposal = motion.default(spec, kind)
    assert proposal.motion.view() == want and proposal.by == "Qurie"
    assert set(proposal.why) == {key for key in want if key != "kind"} and proposal.how
    shown = motion.preview(spec, proposal.motion)
    frames = len(shown["joints"])
    assert frames > 20 and all(len(row) == 6 for row in shown["joints"]) and np.shape(shown["cubes"]) == (frames, 3)
    assert shown["seconds"] == pytest.approx(frames * shown["frame_s"], abs=0.01)
    assert shown["lifted"] and len(shown["start"]) == 6 and len(shown["end"]) == 6
    assert shown["seconds"] <= task.fixed(spec, proposal.motion).cycle_s + shown["frame_s"]


def test_a_fake_agent_reply_is_read_and_bad_replies_are_refused():
    spec = task.Spec(cycle_s=3.0)
    good = motion.check(json.loads(reply()), spec, motion.KINDS, by="Claude", model="claude")
    assert good.motion == task.Swing(50.0, 10.0, -20.0, 2.5) and good.why["every_s"] == "Seen for every_s." and good.how
    lift = motion.check(json.loads(reply("lift")), spec, ("lift",), by="Claude", model="claude")
    assert lift.motion == task.Motion(24.0, 2.0, 12.0, 30.0)
    bad = [
        ({**json.loads(reply()), "kind": "dance"}, "chose a 'dance' motion"),
        (json.loads(reply(shoulder_deg=95)), "outside 10.0° to 70.0°"),
        (json.loads(reply(elbow_deg="ten")), "The elbow bend in the motion was not a number"),
        ({**json.loads(reply()), "why": {"shoulder_deg": "x"}}, "no reason for the elbow bend"),
        ({**json.loads(reply()), "how": " "}, "did not say how our arm"),
        (json.loads(reply("lift")), "not swing"),
    ]
    for raw, said in bad:
        with pytest.raises(motion.NoMotion, match=said):
            motion.check(raw, spec, ("swing",) if said == "not swing" else motion.KINDS, by="Claude", model="claude")
    with pytest.raises(motion.NoMotion, match="no motion in it"):
        motion._json("I think a swing is best.")


@pytest.fixture
def sheet(tmp_path) -> video.Reading:
    picture = tmp_path / "media" / "video-0a1b2c3d-sheet.jpg"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"\xff\xd8\xff\xe0fake")
    return video.Reading(clip=video.Clip(6.0, 160, 120), timing=video.Timing(6.0, 2.0, [1.1, 3.1, 5.1]), sheet=picture, times=[0.0, 0.5])


@pytest.mark.parametrize("name", ["claude", "codex", "gemini"])
def test_each_cli_agent_reads_only_the_contact_sheet(name, sheet, tmp_path, monkeypatch):
    folder, seen = tmp_path / "bin", tmp_path / "seen.txt"
    out = f"echo \"$@\" > {seen}; ls > {seen}.ls; echo '{reply()}'"
    if name == "codex":
        out = f'echo "$@" > {seen}; ls > {seen}.ls; while [ "$1" != "-o" ]; do shift; done; echo \'{reply()}\' > "$2"'
    fake_cli(folder, name, out)
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    proposal = motion.propose(agent.find(name), VIDEO_TASK, task.Spec(cycle_s=2.0), motion.KINDS, reading=sheet)
    assert proposal.motion == task.Swing(50.0, 10.0, -20.0, 2.5) and proposal.by == agent.TITLES[name]
    argv = seen.read_text()
    assert Path(f"{seen}.ls").read_text().split() == [sheet.sheet.name]
    assert "person or another robot" in argv and "SO-101" in argv and sheet.sheet.name in argv
    if name == "claude":
        assert "--tools Read --allowedTools Read(./video-0a1b2c3d-sheet.jpg)" in argv
    if name == "codex":
        assert f"--image {sheet.sheet.name}" in argv.replace(str(Path.cwd()), "") or "--image" in argv
    if name == "gemini":
        assert argv.startswith(f"-p @{sheet.sheet.name} ")


def test_vertex_gets_the_contact_sheet_as_an_image_part(sheet, monkeypatch):
    calls = []

    class Models:
        def generate_content(self, *, model, contents, config):
            calls.append((model, contents, config))
            return SimpleNamespace(text=reply())

    monkeypatch.setattr(agent, "_vertex_client", lambda: SimpleNamespace(models=Models()))
    proposal = motion.propose(agent.find("vertex"), VIDEO_TASK, task.Spec(cycle_s=2.0), motion.KINDS, reading=sheet)
    assert proposal.by == "Gemini"
    ((_, contents, config),) = calls
    image, text = contents
    assert image.inline_data.mime_type == "image/jpeg" and image.inline_data.data == sheet.sheet.read_bytes()
    assert "person or another robot" in text and config.response_mime_type == "application/json"


@needs_ffmpeg
def test_frames_are_read_from_a_video_into_timing_and_a_labelled_sheet(tmp_path):
    made = make_video(tmp_path / "made", period_s=2.0)
    reading = video.read(made, tmp_path / "out" / video.SHEET_NAME)
    assert reading.clip == video.Clip(duration_s=pytest.approx(6.0, abs=0.1), width=160, height=120)
    assert reading.timing.period_s == pytest.approx(2.0, abs=0.1)
    assert len(reading.timing.moves_at) == 3
    assert reading.sheet.is_file() and reading.sheet.read_bytes()[:2] == b"\xff\xd8"
    assert reading.times[:3] == [0.0, 0.5, 1.0] and len(reading.times) == 12
    measured = motion.measured(task.Spec(), reading)
    assert measured.motion == task.Swing(60.0, 30.0, -30.0, pytest.approx(2.0, abs=0.1)) and "Measured" in measured.why["every_s"]


def test_without_ffmpeg_the_video_is_refused_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    with pytest.raises(video.VideoRefused, match="ffmpeg is not installed"):
        video.read(tmp_path / "x.mp4", tmp_path / "sheet.jpg")


def test_a_still_or_short_clip_has_no_period():
    flat = np.zeros((40, 8, 8), np.uint8)
    assert video.timing(flat, 10.0).period_s is None
    assert video.timing(flat[:5], 10.0).period_s is None


@pytest.fixture
def served(settings):
    token = "video-token"
    app = create_app(replace(settings, agent="none"), token)
    with TestClient(app) as browser:
        yield browser, {"Authorization": f"Bearer {token}"}, app


@needs_ffmpeg
def test_upload_keeps_videos_only_with_safe_names_and_a_size_limit(served, tmp_path, monkeypatch):
    browser, auth, app = served
    made = make_video(tmp_path / "made").read_bytes()
    assert browser.post("/api/upload?name=a.mp4", content=made, headers={"Content-Type": "video/mp4"}).status_code == 401
    refused = browser.post("/api/upload?name=a.png", content=made, headers={**auth, "Content-Type": "image/png"})
    assert refused.status_code == 400 and "mp4 or .mov" in refused.json()["detail"]
    fake = browser.post("/api/upload?name=a.mp4", content=b"not a video at all", headers={**auth, "Content-Type": "video/mp4"})
    assert fake.status_code == 400
    kept = browser.post("/api/upload?name=../../etc/IMG%200011.MOV", content=made, headers={**auth, "Content-Type": "video/quicktime"})
    assert kept.status_code == 200
    body = kept.json()
    assert video.ID.match(body["id"]) and body["id"].endswith(".mov") and body["name"] == "IMG 0011.MOV"
    assert body["bytes"] == len(made) and body["duration_s"] == pytest.approx(6.0, abs=0.1)
    media = app.state.session.media()
    assert sorted(path.name for path in media.iterdir()) == sorted([body["id"], body["id"].replace(".mov", ".json")])
    monkeypatch.setattr(video, "MAX_BYTES", 1000)
    big = browser.post("/api/upload?name=a.mp4", content=made, headers={**auth, "Content-Type": "video/mp4"})
    assert big.status_code == 413
    assert len(list(media.iterdir())) == 2
    for bad in ("../spec.json", "video-0000000g.mp4", "video-00000000.mp4"):
        with pytest.raises(video.VideoRefused):
            video.find(media, bad)


def open_session(settings, **changes) -> Session:
    chosen = replace(settings, agent="none", **changes)
    store.add(chosen, "so101")
    return Session(chosen, Hub())


def settle(made: Session) -> dict:
    if made.worker is not None:
        made.worker.join(timeout=120)
    return made.snapshot()


def test_the_session_proposes_a_motion_waits_for_yes_then_plans_heat_calibration(settings):
    made = open_session(settings, agree_motion=True)
    try:
        made.act("send", {"text": TASK})
        state = settle(made)
        assert state["stage"] == "motion" and state["path"][:3] == ["home", "motion", "plan"]
        shown = state["motion"]
        assert shown["state"] == "proposed" and shown["by"] == "Qurie" and shown["values"]["kind"] == "lift"
        assert shown["path"]["lifted"] and shown["summary"].startswith("Grab the weight 24 cm")
        assert state["heat_plan"] is None and not state["crew"]["done"]
        assert client.planned(state)
        lines = client.describe(state, cli.CLI_NEXT)
        assert lines[-1] == f"Next: ask the person, then {cli.CLI_NEXT['motion_ok']}, or {cli.CLI_NEXT['motion_change']}"
        with pytest.raises(ValueError, match="No agent is set up"):
            made.act("motion_change", {"text": "lift it higher"})
        with pytest.raises(ValueError, match="outside"):
            made.act("motion_change", {"values": {"lift_cm": 30}})
        made.act("motion_change", {"values": {"lift_cm": 12}})
        state = settle(made)
        assert state["motion"]["state"] == "proposed" and state["motion"]["values"]["lift_cm"] == 12.0 and state["motion"]["by"] == "you"
        made.act("motion_ok", {})
        state = settle(made)
        assert state["stage"] == "plan" and state["crew"]["done"] and state["heat_plan"] is not None
        assert state["motion"]["state"] == "approved" and made.spec.motion == task.Motion(24.0, 1.6, 12.0, 28.6)
        saved = json.loads(made.settings.path("jobs", made.job, "spec.json").read_text())
        assert task.Spec(**saved["spec"]) == made.spec and saved["agreed"]["by"] == "you"
        assert any(line.startswith("Motion, fixed: Grab the weight") for line in client.describe(state, cli.CLI_NEXT))
    finally:
        made.close()


def test_without_the_switch_a_typed_task_plans_exactly_as_before(settings):
    made = open_session(settings)
    try:
        made.act("send", {"text": TASK})
        state = settle(made)
        assert state["stage"] == "plan" and state["crew"]["done"] and state["motion"] is None and "motion" not in state["path"]
        assert made.spec.motion is None
    finally:
        made.close()


@pytest.mark.parametrize("words", ["lift this", "do a workout motion"])
def test_a_vague_sentence_gets_a_question_asking_for_a_video(settings, words):
    made = open_session(settings, agree_motion=True)
    try:
        made.act("send", {"text": words})
        state = settle(made)
        assert not state["error"] and state["stage"] == "motion"
        assert state["motion"]["state"] == "ask" and state["motion"]["wants"] == "video"
        assert state["motion"]["ask"].startswith("Can you send a short video of the motion you want? A person or another robot doing it is fine.")
        assert client.describe(state, cli.CLI_NEXT)[-1] == f"Next: {cli.CLI_NEXT['motion_change']}"
        made.act("motion_change", {"text": "Lift a 200 g weight 6 times a minute for an hour."})
        state = settle(made)
        assert state["motion"]["state"] == "proposed" and made.request.endswith("for an hour.")
    finally:
        made.close()


def test_a_clear_sentence_that_misses_only_numbers_asks_for_them_in_words(settings):
    made = open_session(settings, agree_motion=True)
    try:
        made.act("send", {"text": "Lift a 200 g weight 6 times a minute"})
        state = settle(made)
        assert state["motion"]["state"] == "ask" and state["motion"]["wants"] == "words" and "how long it runs" in state["motion"]["ask"]
    finally:
        made.close()


def keep_video(made: Session, tmp_path: Path) -> dict:
    source = make_video(tmp_path / "made", period_s=2.0)
    path = video.target(made.media(), "video/mp4", "clip.mp4")
    shutil.copyfile(source, path)
    return video.accept(path, "clip.mp4")


@needs_ffmpeg
def test_a_video_with_no_agent_gives_a_measured_swing_that_can_be_fixed(settings, tmp_path):
    made = open_session(settings)
    try:
        kept = keep_video(made, tmp_path)
        made.act("send", {"text": VIDEO_TASK, "video": kept["id"]})
        state = settle(made)
        assert state["video"]["name"] == "clip.mp4" and state["stage"] == "motion"
        shown = state["motion"]
        assert shown["state"] == "proposed" and shown["values"]["kind"] == "swing" and shown["values"]["every_s"] == pytest.approx(2.0, abs=0.1)
        assert shown["measured"]["period_s"] == pytest.approx(2.0, abs=0.1) and shown["video"]["id"] == kept["id"]
        assert (made.media() / f"{Path(kept['id']).stem}-{video.SHEET_NAME}").is_file()
        assert shown["question"]["text"] == motion.TIPPING and [choice["id"] for choice in shown["question"]["choices"]] == ["A", "B"]
        made.act("motion_choose", {"choice": "B"})
        state = settle(made)
        assert state["motion"]["question"] is None and state["motion"]["values"]["elbow_deg"] == 0.0 and state["motion"]["values"]["wrist_deg"] == -60.0
        made.act("motion_ok", {})
        state = settle(made)
        assert state["stage"] == "plan" and state["crew"]["done"] and state["heat_plan"] is not None
        assert made.spec.carry and made.spec.cycle_s == pytest.approx(2.0, abs=0.1) and made.spec.minutes == 60.0
        assert made.spec.motion == task.Swing(60.0, 0.0, -60.0, made.spec.cycle_s)
    finally:
        made.close()


@needs_ffmpeg
def test_an_agent_reads_the_video_and_revises_it_from_a_typed_correction(settings, tmp_path, monkeypatch):
    asked = []

    def ask_cli(found, prompt, timeout_s, image=None):
        asked.append((prompt, image))
        return reply(elbow_deg=0) if "keep the elbow straight" in prompt else reply()

    monkeypatch.setattr(agent, "ask_cli", ask_cli)
    monkeypatch.setattr(module.agent, "find", lambda choice: agent.Agent("claude", "/fake/claude"))
    made = open_session(settings)
    try:
        kept = keep_video(made, tmp_path)
        made.act("send", {"text": VIDEO_TASK, "video": kept["id"]})
        state = settle(made)
        shown = state["motion"]
        assert shown["by"] == "Claude" and shown["values"] == {"kind": "swing", "shoulder_deg": 50.0, "elbow_deg": 10.0, "wrist_deg": -20.0, "every_s": 2.5}
        assert shown["why"]["every_s"] == "Seen for every_s." and shown["how"] == "Our arm swings from the shoulder."
        prompt, image = next(item for item in asked if item[1] is not None)
        assert len(asked) == 1
        assert image is not None and image.is_file() and "repeats every 2.0" in prompt and "person or another robot" in prompt
        made.act("motion_change", {"text": "keep the elbow straight"})
        assert made.snapshot()["motion"]["state"] == "thinking"
        state = settle(made)
        assert state["motion"]["values"]["elbow_deg"] == 0.0 and state["motion"]["asked"] == "keep the elbow straight"
        assert "Previous motion: kind=swing, shoulder_deg=50.0" in asked[-1][0] and asked[-1][1] == image
    finally:
        made.close()


@needs_ffmpeg
def test_a_bad_agent_reply_falls_back_to_the_measured_swing_and_says_why(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "ask_cli", lambda *args, **kwargs: reply(shoulder_deg=120))
    monkeypatch.setattr(module.agent, "find", lambda choice: agent.Agent("codex", "/fake/codex"))
    made = open_session(settings)
    try:
        made.act("send", {"text": VIDEO_TASK, "video": keep_video(made, tmp_path)["id"]})
        shown = settle(made)["motion"]
        assert shown["by"] == "Qurie" and shown["values"]["shoulder_deg"] == 60.0
        assert shown["note"].startswith("No motion from Codex: The shoulder swing is 120°")
    finally:
        made.close()


def test_a_send_with_an_unknown_video_is_refused(settings):
    made = open_session(settings)
    try:
        with pytest.raises(ValueError, match="not in this task"):
            made.act("send", {"text": VIDEO_TASK, "video": "video-00000000.mp4"})
    finally:
        made.close()


def test_the_cli_and_mcp_expose_the_motion_actions(tmp_path):
    parsed = cli.build_parser().parse_args(["motion", "change", "--shoulder-deg", "50", "--wait"])
    assert parsed.shoulder_deg == 50.0 and parsed.text == "" and parsed.run is cli._motion_change
    assert cli.build_parser().parse_args(["motion", "ok"]).run is cli._motion_ok
    assert cli.build_parser().parse_args(["away", "start", "Swing it", "--motion-from", "abcd1234"]).motion_from == "abcd1234"
    tools = {tool.name for tool in anyio.run(mcp_server.build(Settings(home=tmp_path)).list_tools)}
    assert {"qurie_motion_ok", "qurie_motion_change", "qurie_motion_choose"} <= tools


def test_the_motion_step_is_on_by_default_and_the_environment_can_turn_it_off(tmp_path, monkeypatch):
    for name in ("QURIE_AGREE_MOTION", "QURIE_AGREE_MOTION"):
        monkeypatch.delenv(name, raising=False)
    assert Settings(home=tmp_path).agree_motion and Settings.from_env(tmp_path).agree_motion
    monkeypatch.setenv("QURIE_AGREE_MOTION", "0")
    assert not Settings.from_env(tmp_path).agree_motion
    monkeypatch.delenv("QURIE_AGREE_MOTION")
    monkeypatch.setenv("QURIE_AGREE_MOTION", "0")
    assert not Settings.from_env(tmp_path).agree_motion


def test_a_typed_task_goes_through_the_motion_step_with_default_settings(tmp_path):
    chosen = Settings(home=tmp_path / ".qurie", arm="sim", host="127.0.0.1", port=0, agent="none")
    store.add(chosen, "so101")
    made = Session(chosen, Hub())
    try:
        made.act("send", {"text": TASK})
        state = settle(made)
        assert state["stage"] == "motion" and state["motion"]["state"] == "proposed" and state["heat_plan"] is None
        made.act("motion_ok", {})
        state = settle(made)
        assert state["stage"] == "plan" and state["heat_plan"]["agreed"] is False and made.spec.motion is not None
    finally:
        made.close()


def open_reply() -> str:
    body = json.loads(reply())
    body["open"] = [
        {
            "question": "At the top, does the weight tip up or stay level?",
            "choices": [
                {"label": "Tips up with the arm", "motion": {"wrist_deg": -10}},
                {"label": "Stays level", "motion": {"wrist_deg": -60}},
                {"label": "Out of range", "motion": {"wrist_deg": -170}},
                {"label": "", "motion": {"wrist_deg": -30}},
            ],
        },
        {"question": "How fast?", "choices": [{"label": "Like the video", "motion": {"every_s": 2.5}}, {"label": "Slower", "motion": {"kind": "swing", "every_s": 4.0}}]},
        {"question": "Only one way", "choices": [{"label": "The one", "motion": {"wrist_deg": -10}}]},
    ]
    return json.dumps(body)


def test_open_questions_from_the_agent_keep_only_valid_distinct_choices():
    proposal = motion.check(json.loads(open_reply()), task.Spec(cycle_s=2.5), motion.KINDS, by="Claude", model="claude")
    assert [asked.text for asked in proposal.questions] == ["At the top, does the weight tip up or stay level?", "How fast?"]
    tip, pace = proposal.questions
    assert [(option.label, option.changes) for option in tip.options] == [("Tips up with the arm", {"wrist_deg": -10.0}), ("Stays level", {"wrist_deg": -60.0})]
    assert [option.changes for option in pace.options] == [{}, {"every_s": 4.0}]
    assert "open" in motion.SYSTEM and "2 or 3 choices" in motion.SYSTEM


def test_the_swing_question_offers_tipping_up_or_staying_level_and_both_are_reachable():
    base = task.Swing(60.0, 30.0, -30.0, 3.0)
    asked = motion.tipping(task.Spec(cycle_s=3.0), base)
    tips, level = (motion.merged(task.Spec(cycle_s=3.0), base, option) for option in asked.options)
    start, far = level.poses()
    assert np.degrees((far - start)[1:4].sum()) == pytest.approx(0.0, abs=1e-9)
    start, far = tips.poses()
    assert np.degrees((far - start)[1:4].sum()) == pytest.approx(base.shoulder_deg)
    for chosen in (tips, level):
        assert motion.preview(task.Spec(cycle_s=3.0), chosen)["lifted"]


@needs_ffmpeg
def test_yes_waits_until_every_open_question_is_answered(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "ask_cli", lambda *args, **kwargs: open_reply())
    monkeypatch.setattr(module.agent, "find", lambda choice: agent.Agent("gemini", "/fake/gemini"))
    made = open_session(settings)
    try:
        made.act("send", {"text": VIDEO_TASK, "video": keep_video(made, tmp_path)["id"]})
        state = settle(made)
        asked = state["motion"]["question"]
        assert asked["text"].startswith("At the top") and state["motion"]["left"] == 1
        assert [choice["values"]["wrist_deg"] for choice in asked["choices"]] == [-10.0, -60.0]
        assert all(choice["path"]["lifted"] and len(choice["path"]["joints"]) > 20 for choice in asked["choices"])
        assert client.describe(state, cli.CLI_NEXT)[-1].startswith(f"Next: ask the person, then {cli.CLI_NEXT['motion_choose']}")
        with pytest.raises(ValueError, match="Answer this first: At the top"):
            made.act("motion_ok", {})
        with pytest.raises(ValueError, match="Pick one of the choices: A, B"):
            made.act("motion_choose", {"choice": "9"})
        made.act("motion_choose", {"choice": "B"})
        state = settle(made)
        assert state["motion"]["values"]["wrist_deg"] == -60.0 and state["motion"]["why"]["wrist_deg"] == "You chose: Stays level"
        assert state["motion"]["question"]["text"] == "How fast?" and state["motion"]["left"] == 0
        made.act("motion_choose", {"choice": "B"})
        state = settle(made)
        assert state["motion"]["question"] is None and state["motion"]["values"] == {"kind": "swing", "shoulder_deg": 50.0, "elbow_deg": 10.0, "wrist_deg": -60.0, "every_s": 4.0}
        assert state["motion"]["by"] == "Gemini"
        made.act("motion_ok", {})
        assert settle(made)["stage"] == "plan"
    finally:
        made.close()
