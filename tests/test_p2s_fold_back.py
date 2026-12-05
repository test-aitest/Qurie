import numpy as np

from qurie.arm import home
from qurie.arm.home import FoldBack, Trail
from qurie.arm.sim_arm import SimArm


def test_the_trail_keeps_one_loop_free_path_from_where_the_arm_rested():
    trail = Trail(np.zeros(6))
    for elbow in np.radians([1, 3, 6, 9, 12, 9, 6, 20]):
        trail.mark(np.array([0, 0, elbow, 0, 0, 0]))
    elbows = [round(float(np.degrees(p[2]))) for p in trail.points]
    assert elbows == [0, 3, 6, 20]
    path = trail.way_back(np.array([0, 0, np.radians(21), 0, 0, 0]))
    steps = np.diff(np.array([np.array([0, 0, np.radians(21), 0, 0, 0])] + path), axis=0)
    assert np.max(np.abs(steps)) <= home.STEP_RAD + 1e-9
    assert np.allclose(path[-1], trail.start)
    for point in trail.points:
        assert any(np.allclose(step, point) for step in path)


def test_folding_back_retraces_the_way_it_came_slowly_and_lets_go_only_at_rest():
    arm = SimArm(seed=1)
    trail = Trail(arm.read_radians())
    arm.hold_pose(arm.read_radians())
    for pose in np.linspace(arm.read_radians(), [0.3, -0.6, 0.9, 0.4, 0.0, 0.2], 40):
        arm.move(pose, 0.1)
        arm.advance(0.1)
        trail.mark(arm.read_radians())
    away = arm.read_radians()
    fold = FoldBack(arm, trail.way_back(away), trail.start)
    seen = [away]
    while fold.state == "run":
        fold.tick()
        seen.append(arm.read_radians())
    assert fold.state == "done"
    assert not any(arm.torque_on)
    assert np.max(np.abs(arm.read_radians() - trail.start)) <= home.REST_RAD
    speeds = np.abs(np.diff(np.array(seen), axis=0)) / home.STEP_S
    assert np.max(speeds) < np.radians(9.0)
    arm.close()


class ArmThatStops:
    def __init__(self, stuck_joint: int):
        self.pose = np.zeros(6)
        self.stuck_joint = stuck_joint
        self.held = 0
        self.released = 0

    def read_radians(self):
        return self.pose.copy()

    def hold_pose(self, pose):
        self.pose = np.array(pose, float)

    def move(self, pose, seconds):
        moved = np.array(pose, float)
        moved[self.stuck_joint] = self.pose[self.stuck_joint]
        self.pose = moved

    def hold(self):
        self.held += 1

    def release(self):
        self.released += 1


def test_a_joint_that_does_not_follow_stops_the_fold_and_keeps_the_arm_held():
    arm = ArmThatStops(stuck_joint=2)
    route = [np.array([0, 0, -np.radians(3) * i, 0, 0, 0]) for i in range(1, 11)]
    fold = FoldBack(arm, route, route[-1])
    for _ in range(40):
        fold.tick()
    assert fold.state == "stuck"
    assert "elbow did not follow" in fold.detail
    assert arm.held == 1 and arm.released == 0
