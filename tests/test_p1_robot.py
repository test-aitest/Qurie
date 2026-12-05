import json

import numpy as np
import pytest

from qurie.robots import catalog, model_view, store

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def test_catalog_lists_so101_first_with_its_six_motor_joints():
    first = catalog.ROBOTS[0]
    assert first.id == "so101"
    assert first.joints == tuple(SO101_JOINTS)
    assert catalog.find("SO-ARM101").id == "so101"
    assert catalog.find("so101_follower").id == "so101"
    assert catalog.find("unknown arm") is None


def test_add_writes_a_lock_that_pins_the_exact_model(settings):
    robot = store.add(settings, "so101")
    lock = json.loads((settings.home / "robot" / "source.lock").read_text())
    assert lock["robot"] == "so101"
    assert lock["menagerie"] == "robotstudio_so101"
    assert len(lock["sha256"]) == 64
    assert len(lock["commit"]) == 40
    assert lock["license"] == "Apache-2.0"
    assert robot.joints == SO101_JOINTS


def test_load_reuses_the_pinned_model_without_the_network(settings, monkeypatch):
    store.add(settings, "so101")
    import mujoco_menagerie

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(mujoco_menagerie.Cache, "resolve", no_network)
    robot = store.load(settings)
    assert robot.model.nu == 6


def test_verify_rejects_a_model_whose_joints_do_not_match_the_motors():
    with pytest.raises(store.ModelMismatch):
        store.check_joints(["joint1", "joint2"], catalog.find("so101"))


def test_model_view_matches_mujoco_body_poses(settings):
    robot = store.add(settings, "so101")
    view = model_view.describe(robot.model)
    assert {g["type"] for g in view["geoms"]} <= {"mesh", "box", "sphere", "cylinder", "capsule", "plane", "ellipsoid"}
    assert any(g["type"] == "mesh" for g in view["geoms"])
    for g in view["geoms"]:
        if g["type"] == "mesh":
            assert 0 <= g["mesh"] < len(view["meshes"])
    blob = model_view.mesh_bytes(robot.model, 0)
    mesh = view["meshes"][0]
    assert len(blob) == 4 * 3 * (mesh["nvert"] + mesh["nface"])
    import mujoco

    data = mujoco.MjData(robot.model)
    data.qpos[:] = [0.1, -0.4, 0.5, 0.2, 0.3, 0.1]
    mujoco.mj_forward(robot.model, data)
    poses = model_view.body_poses(robot.model, data)
    assert poses.shape == (robot.model.nbody, 7)
    assert np.allclose(poses[:, :3], data.xpos)
    assert np.allclose(poses[:, 3:], data.xquat)
