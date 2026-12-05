from dataclasses import dataclass

import mujoco
import numpy as np

from qurie.sim import ik


@dataclass(frozen=True)
class PlanarArm:
    base: np.ndarray
    lengths: tuple[float, float, float]
    angles: tuple[float, float, float]
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "PlanarArm":
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        anchors = [data.xanchor[model.joint(name).id][[0, 2]] for name in ik.ARM]
        tip = data.site_xpos[model.site(ik.SITE).id][[0, 2]]
        links = [anchors[1] - anchors[0], anchors[2] - anchors[1], tip - anchors[2]]
        ranges = np.array([model.jnt_range[model.joint(name).id] for name in ik.ARM])
        return cls(
            base=anchors[0],
            lengths=tuple(float(np.hypot(*v)) for v in links),
            angles=tuple(float(np.arctan2(v[1], v[0])) for v in links),
            lower=ranges[:, 0],
            upper=ranges[:, 1],
        )

    def solve(self, x: np.ndarray, z: np.ndarray, pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, z, pitch = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float), np.asarray(pitch, float))
        l1, l2, l3 = self.lengths
        f1, f2, f3 = self.angles
        wx = x - l3 * np.sin(pitch) - self.base[0]
        wz = z + l3 * np.cos(pitch) - self.base[1]
        reach2 = wx**2 + wz**2
        cos_bend = (reach2 - l1**2 - l2**2) / (2 * l1 * l2)
        within = np.abs(cos_bend) <= 1.0
        bend = -np.arccos(np.clip(cos_bend, -1.0, 1.0))
        a1 = np.arctan2(wz, wx) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
        a2 = a1 + bend
        q1 = f1 - a1
        q2 = f2 - a2 - q1
        total = f3 - (pitch - np.pi / 2)
        q3 = total - q1 - q2
        q = np.stack([q1, q2, q3], axis=-1)
        q = (q + np.pi) % (2 * np.pi) - np.pi
        ok = within & np.all((q >= self.lower) & (q <= self.upper), axis=-1)
        return q, ok
