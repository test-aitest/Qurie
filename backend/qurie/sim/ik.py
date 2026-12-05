import mujoco
import numpy as np

from qurie.sim.so101 import GRIP_SITE, JOINTS

ARM = ("shoulder_lift", "elbow_flex", "wrist_flex")
SITE = GRIP_SITE
MAX_STEP = 0.15


def site_pose(model: mujoco.MjModel, data: mujoco.MjData, qpos_index: list[int], pose: np.ndarray) -> tuple[np.ndarray, float]:
    data.qpos[qpos_index] = pose
    mujoco.mj_kinematics(model, data)
    tip = data.site_xpos[model.site(SITE).id].copy()
    pointing = tip - data.xpos[model.body("wrist").id]
    return tip, float(np.arctan2(pointing[0], -pointing[2]))


def solve(model: mujoco.MjModel, target: np.ndarray, pitch: float, guess: np.ndarray, iterations: int = 200) -> tuple[np.ndarray, float]:
    data = mujoco.MjData(model)
    qpos_index = [int(model.jnt_qposadr[model.joint(name).id]) for name in JOINTS]
    arm = [JOINTS.index(name) for name in ARM]
    ranges = np.array([model.jnt_range[model.joint(name).id] for name in ARM])
    pose = np.array(guess, float)

    def residual(values: np.ndarray) -> np.ndarray:
        trial = pose.copy()
        trial[arm] = values
        position, pointing = site_pose(model, data, qpos_index, trial)
        return np.array([position[0] - target[0], position[2] - target[2], 0.05 * (pointing - pitch)])

    values = pose[arm].copy()
    for _ in range(iterations):
        current = residual(values)
        if np.linalg.norm(current) < 1e-7:
            break
        jacobian = np.zeros((3, 3))
        for column in range(3):
            shifted = values.copy()
            shifted[column] += 1e-6
            jacobian[:, column] = (residual(shifted) - current) / 1e-6
        update = np.linalg.solve(jacobian.T @ jacobian + 1e-8 * np.eye(3), -jacobian.T @ current)
        largest = float(np.max(np.abs(update)))
        if largest > MAX_STEP:
            update *= MAX_STEP / largest
        values = np.clip(values + update, ranges[:, 0], ranges[:, 1])
    pose[arm] = values
    return pose, float(np.linalg.norm(residual(values)))
