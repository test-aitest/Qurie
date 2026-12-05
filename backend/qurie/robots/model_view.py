import mujoco
import numpy as np

GEOM_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


def _visual_group(model: mujoco.MjModel) -> int:
    groups = {int(g) for g in model.geom_group}
    return 2 if 2 in groups else min(groups)


def _rgba(model: mujoco.MjModel, geom: int) -> list[float]:
    material = int(model.geom_matid[geom])
    if material >= 0:
        return [round(float(v), 4) for v in model.mat_rgba[material]]
    return [round(float(v), 4) for v in model.geom_rgba[geom]]


def _joint_of(model: mujoco.MjModel, body: int) -> dict | None:
    count = int(model.body_jntnum[body])
    if count == 0:
        return None
    joint = int(model.body_jntadr[body])
    kind = {int(mujoco.mjtJoint.mjJNT_HINGE): "hinge", int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_BALL): "ball"}[
        int(model.jnt_type[joint])
    ]
    return {"name": model.joint(joint).name, "type": kind, "axis": [round(float(v), 6) for v in model.jnt_axis[joint]], "pos": [round(float(v), 6) for v in model.jnt_pos[joint]]}


def describe(model: mujoco.MjModel, kinematics: bool = False) -> dict:
    group = _visual_group(model)
    bodies = []
    for i in range(model.nbody):
        row = {"id": i, "name": model.body(i).name, "parent": int(model.body_parentid[i])}
        if kinematics:
            row.update(pos=[round(float(v), 6) for v in model.body_pos[i]], quat=[round(float(v), 6) for v in model.body_quat[i]], joint=_joint_of(model, i))
        bodies.append(row)
    geoms = []
    for i in range(model.ngeom):
        kind = GEOM_TYPES.get(int(model.geom_type[i]))
        if kind is None or int(model.geom_group[i]) != group:
            continue
        geoms.append(
            {
                "body": int(model.geom_bodyid[i]),
                "type": kind,
                "size": [round(float(v), 6) for v in model.geom_size[i]],
                "pos": [round(float(v), 6) for v in model.geom_pos[i]],
                "quat": [round(float(v), 6) for v in model.geom_quat[i]],
                "rgba": _rgba(model, i),
                "mesh": int(model.geom_dataid[i]) if kind == "mesh" else -1,
            }
        )
    meshes = [{"id": i, "name": model.mesh(i).name, "nvert": int(model.mesh_vertnum[i]), "nface": int(model.mesh_facenum[i])} for i in range(model.nmesh)]
    joints = [model.joint(i).name for i in range(model.njnt)]
    sites = [
        {"name": model.site(i).name, "body": int(model.site_bodyid[i]), "pos": [round(float(v), 6) for v in model.site_pos[i]], "quat": [round(float(v), 6) for v in model.site_quat[i]]}
        for i in range(model.nsite)
    ]
    return {"bodies": bodies, "geoms": geoms, "meshes": meshes, "joints": joints, "sites": sites}


def mesh_bytes(model: mujoco.MjModel, mesh: int) -> bytes:
    v0, nv = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    f0, nf = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    verts = np.ascontiguousarray(model.mesh_vert[v0 : v0 + nv], dtype=np.float32)
    faces = np.ascontiguousarray(model.mesh_face[f0 : f0 + nf], dtype=np.uint32)
    return verts.tobytes() + faces.tobytes()


def body_poses(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.concatenate([data.xpos, data.xquat], axis=1).astype(np.float64)
