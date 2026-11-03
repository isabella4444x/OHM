"""CPU geometry fitting used internally by the sitting RL environment.

Unique fitted references are shared by environments. Planar rigid transforms are
sampled separately and preserve their validated floor/furniture contacts exactly.
"""

from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.ndimage import binary_opening, gaussian_filter1d
from scipy.spatial.transform import Rotation


def angular_velocity(quat, dt):
    r = Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4))
    matrices = r.as_matrix().reshape(quat.shape[:-1] + (3, 3))
    rel = matrices[1:] @ np.swapaxes(matrices[:-1], -1, -2)
    vel = (
        Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(quat[1:].shape[:-1] + (3,))
        / dt
    )
    return np.concatenate([vel, vel[-1:]], axis=0)


def infer_seated_frames(model, qpos, addresses, support_geoms, seat, labels, fps):
    """Find sustained seat support, not incidental contact with any stool part.

    Canonical object labels aggregate the seat and all four legs. A hip touching
    a leg while approaching/getting up must not impose a seat-height constraint.
    Evaluate the unchanged source geometry once to select support frames; keep
    this mask fixed when checking the scaled candidate.
    """
    parts = labels["contact_part_names"].tolist()
    target = labels["contact_target_names"].tolist().index("object")
    indices = [parts.index(name) for name in ("Pelvis", "L_Hip", "R_Hip")]
    object_contact = labels["contact"][:, indices, target].any(axis=1)
    if len(object_contact) != len(qpos):
        raise ValueError("Sitting motion/contact frame counts differ")
    seated = np.zeros(len(qpos), dtype=bool)
    data = mujoco.MjData(model)
    for frame in np.flatnonzero(object_contact):
        data.qpos[:7] = qpos[frame, :7]
        data.qpos[addresses] = qpos[frame, 7:]
        mujoco.mj_forward(model, data)
        distance = min(
            mujoco.mj_geomDistance(model, data, geom, seat, 1.0, None) for geom in support_geoms
        )
        seated[frame] = distance <= 0.03
    # An isolated grazing contact is not a seated phase. Do not bridge standing
    # frames or expand the contact interval across sit-down/get-up transitions.
    return binary_opening(seated, structure=np.ones(max(1, round(fps * 0.1)), dtype=bool))


def generate(
    motion,
    contact,
    out,
    rng,
    scale_bounds,
    translation_range,
    yaw_range,
    randomize_scale,
    randomize_pose,
):
    a = dict(np.load(motion, allow_pickle=False))
    labels = np.load(contact, allow_pickle=False)
    xml = Path(str(a["scene_xml_path"].item()).replace("/root/OHM/", str(Path(__file__).resolve().parents[4]) + "/"))
    urdf = Path(str(a["object_urdf_path"].item()).replace("/root/OHM/", str(Path(__file__).resolve().parents[4]) + "/"))
    xml_text = xml.read_text().replace("/root/OHM/", str(Path(__file__).resolve().parents[4]) + "/")
    model = mujoco.MjModel.from_xml_string(xml_text)
    data = mujoco.MjData(model)
    fps = float(np.asarray(a["fps"]).item())
    q0 = a["joint_pos"].astype(float)
    adr = np.array([model.jnt_qposadr[model.joint(str(n)).id] for n in a["joint_names"]])
    va = np.array([model.jnt_dofadr[model.joint(str(n)).id] for n in a["joint_names"]])
    seat = model.geom("seat").id
    furniture = model.body("sit_support").id
    support = [
        model.geom(n).id
        for n in ("pelvis_contour_link", "left_hip_pitch_link", "right_hip_pitch_link")
    ]
    feet = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    configs = xml.parent / "sitting_support.json"
    if configs.exists():
        windows = json.loads(configs.read_text())["windows"]
        seated = np.array(
            [any(s + 8 <= f * 30 / fps <= e - 8 for s, e in windows) for f in range(len(q0))]
        )
    else:
        seated = infer_seated_frames(model, q0, adr, support, seat, labels, fps)
    if not seated.any():
        raise ValueError(f"No sustained seated support found in reference: {motion}")
    weights = gaussian_filter1d(seated.astype(float), max(1.0, fps * 0.12))
    anchor = model.geom_pos[seat].copy()
    anchor[2] = 0
    top = float(model.geom_pos[seat, 2] + model.geom_size[seat, 2])
    scale = rng.uniform(scale_bounds[:, 0], scale_bounds[:, 1]) if randomize_scale else np.ones(3)
    translation = (
        rng.uniform(-translation_range, translation_range) if randomize_pose else np.zeros(2)
    )
    yaw = float(rng.uniform(-yaw_range, yaw_range)) if randomize_pose else 0.0
    r = Rotation.from_euler("z", yaw).as_matrix()
    affine = np.eye(4)
    affine[:3, :3] = r @ np.diag(scale)
    affine[:3, 3] = anchor + np.r_[translation, 0.0] - affine[:3, :3] @ anchor

    tree = ET.ElementTree(ET.fromstring(xml_text))
    for g in tree.getroot().findall('.//body[@name="sit_support"]/geom'):
        pos = np.fromstring(g.get("pos"), sep=" ")
        size = np.fromstring(g.get("size"), sep=" ")
        g.set("pos", " ".join(map(str, anchor + (pos - anchor) * scale)))
        g.set("size", " ".join(map(str, size * scale)))
    out.mkdir(parents=True, exist_ok=True)
    scene = out / "scene.xml"
    tree.write(scene)
    scaled = mujoco.MjModel.from_xml_path(str(scene))
    sd = mujoco.MjData(scaled)
    q = q0.copy()
    q[:, 2] += (scale[2] - 1) * top * weights
    base_pen, new_pen, gaps, foot_errors = [], [], [], []
    base_all_pen, all_pen, foot_angle_errors = [], [], []
    for f in range(len(q)):
        data.qpos[:7] = q0[f, :7]
        data.qpos[adr] = q0[f, 7:]
        mujoco.mj_forward(model, data)
        base_all_pen.append(min([float(c.dist) for c in data.contact], default=0.0))
        targets = [(data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()) for b in feet]
        base_pen.append(
            min(
                [float(c.dist) for c in data.contact if furniture in model.geom_bodyid[c.geom]],
                default=0.0,
            )
        )
        sd.qpos[:7] = q[f, :7]
        sd.qpos[adr] = q[f, 7:]
        # Restore stance-foot pose using only that leg's six joints; root motion is coupled to seat height.
        for side, body in enumerate(feet):
            cols = va[side * 6 : side * 6 + 6]
            qcols = adr[side * 6 : side * 6 + 6]
            target, orientation = targets[side]
            for _ in range(8):
                mujoco.mj_forward(scaled, sd)
                err = np.r_[
                    target - sd.xpos[body],
                    Rotation.from_matrix(orientation @ sd.xmat[body].reshape(3, 3).T).as_rotvec(),
                ]
                if np.linalg.norm(err) < 1e-5:
                    break
                jp = np.zeros((3, scaled.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(scaled, sd, jp, jr, body)
                jac = np.vstack([jp[:, cols], jr[:, cols]])
                step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(6), jac.T @ err)
                sd.qpos[qcols] += np.clip(step, -0.08, 0.08)
                for index in range(side * 6, side * 6 + 6):
                    joint = scaled.joint(str(a["joint_names"][index]))
                    sd.qpos[adr[index]] = np.clip(sd.qpos[adr[index]], *scaled.jnt_range[joint.id])
            mujoco.mj_forward(scaled, sd)
            foot_errors.append(float(np.linalg.norm(sd.xpos[body] - target)))
            foot_angle_errors.append(
                float(
                    np.linalg.norm(
                        Rotation.from_matrix(
                            orientation @ sd.xmat[body].reshape(3, 3).T
                        ).as_rotvec()
                    )
                )
            )
        all_pen.append(min([float(c.dist) for c in sd.contact], default=0.0))
        q[f, :7] = sd.qpos[:7]
        q[f, 7:] = sd.qpos[adr]
        new_pen.append(
            min(
                [float(c.dist) for c in sd.contact if furniture in scaled.geom_bodyid[c.geom]],
                default=0.0,
            )
        )
        if seated[f]:
            gaps.append(
                min(mujoco.mj_geomDistance(scaled, sd, g, seat, 1.0, None) for g in support)
            )
    audit = dict(
        seated_frame_count=int(seated.sum()),
        scale=scale.tolist(),
        translation_xy=translation.tolist(),
        yaw=yaw,
        max_penetration_m=float(-min(new_pen)),
        baseline_penetration_m=float(-min(base_pen)),
        seated_max_gap_m=float(max(gaps, default=0)),
        max_foot_pose_error_m=float(max(foot_errors)),
        max_foot_orientation_error_rad=float(max(foot_angle_errors)),
        all_collision_max_penetration_m=float(-min(all_pen)),
        baseline_all_collision_max_penetration_m=float(-min(base_all_pen)),
    )
    # Never silently publish a scale sample which invalidates seat/foot contact.
    if (
        np.any(np.array(new_pen) < np.minimum(-0.008, np.array(base_pen) - 0.002))
        or np.any(np.array(all_pen) < np.minimum(-0.008, np.array(base_all_pen) - 0.002))
        or max(gaps, default=0) > 0.03
        or max(foot_errors) > 0.01
        or max(foot_angle_errors) > 0.02
    ):
        return None, audit
    # Apply the SAME rigid transform to the entire reference and scaled furniture.
    q[:, :3] = (q[:, :3] - anchor) @ r.T + anchor + np.r_[translation, 0.0]
    qr = Rotation.from_euler("z", yaw) * Rotation.from_quat(q[:, [4, 5, 6, 3]])
    q[:, 3:7] = qr.as_quat()[:, [3, 0, 1, 2]]
    for g in tree.getroot().findall('.//body[@name="sit_support"]/geom'):
        pos = np.fromstring(g.get("pos"), sep=" ")
        g.set("pos", " ".join(map(str, (pos - anchor) @ r.T + anchor + np.r_[translation, 0.0])))
        g.set("quat", " ".join(map(str, Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]])))
    tree.write(scene)
    ut = ET.parse(urdf)
    for tag in ("visual", "collision"):
        for element in ut.getroot().findall(".//" + tag):
            box = element.find("geometry/box")
            if box is None:
                raise ValueError("Only primitive four-leg stool assets are supported")
            origin = element.find("origin")
            pos = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            origin.set("xyz", " ".join(map(str, affine[:3, :3] @ pos + affine[:3, 3])))
            origin.set("rpy", f"0 0 {yaw}")
            box.set("size", " ".join(map(str, np.fromstring(box.get("size"), sep=" ") * scale)))
    ut.write(out / "stool.urdf")
    final_model = mujoco.MjModel.from_xml_path(str(scene))
    fd = mujoco.MjData(final_model)
    ids = [final_model.body(str(n)).id for n in a["body_names"]]
    pos = []
    quat = []
    for row in q:
        fd.qpos[:7] = row[:7]
        fd.qpos[adr] = row[7:]
        mujoco.mj_forward(final_model, fd)
        pos.append(fd.xpos[ids].copy())
        quat.append(fd.xquat[ids].copy())
    a["joint_pos"] = q.astype(np.float32)
    a["body_pos_w"] = np.array(pos, dtype=np.float32)
    a["body_quat_w"] = np.array(quat, dtype=np.float32)
    dt = 1 / fps
    a["joint_vel"] = np.concatenate(
        [
            np.gradient(q[:, :3], dt, axis=0),
            angular_velocity(q[:, 3:7], dt),
            np.gradient(q[:, 7:], dt, axis=0),
        ],
        axis=-1,
    ).astype(np.float32)
    a["body_lin_vel_w"] = np.gradient(a["body_pos_w"], dt, axis=0).astype(np.float32)
    a["body_ang_vel_w"] = angular_velocity(a["body_quat_w"], dt).astype(np.float32)
    a["scene_xml_path"] = np.array(str(scene))
    a["object_urdf_path"] = np.array(str(out / "stool.urdf"))
    np.savez_compressed(out / "motion.npz", **a)
    from ohm.retarget.data_conversion.process_contact import compute_contacts

    recomputed = compute_contacts(a, scene, 0.03, 0.03, 0.25, ("sit_support",))
    np.savez_compressed(out / "contact.npz", **recomputed)
    entry = dict(
        motion=str(out / "motion.npz"),
        contact=str(out / "contact.npz"),
        matrix=affine.tolist(),
        audit=audit,
    )
    (out / "audit.json").write_text(json.dumps(entry, indent=2))
    return entry, audit


def prepare(request):
    """Validate unique geometries once, then assign complete pairs to environments."""
    cfg = json.loads(Path(request).read_text())
    out = Path(request).parent
    rng = np.random.default_rng(cfg["seed"])
    refs = []
    entries = [None] * cfg["num_envs"]
    rejected = []
    import math

    motions = cfg["motions"]
    contacts = cfg["contacts"]
    for source_id, (motion, contact) in enumerate(zip(motions, contacts, strict=True)):
        env_ids = list(range(source_id, cfg["num_envs"], len(motions)))
        with np.load(motion, allow_pickle=False) as data:
            xml = Path(str(data["scene_xml_path"].item()).replace("/root/OHM/", str(Path(__file__).resolve().parents[4]) + "/"))
        tree = ET.parse(xml)
        gs = tree.getroot().findall('.//body[@name="sit_support"]/geom')
        if len(gs) != 5 or any(g.get("contype") == "0" and g.get("conaffinity") == "0" for g in gs):
            raise ValueError(f"Expected a fully collidable seat and four legs: {xml}")
        seat = next(g for g in gs if g.get("name") == "seat")
        anchor = np.fromstring(seat.get("pos"), sep=" ")
        anchor[2] = 0
        original, audit = generate(
            motion,
            contact,
            out / str(len(refs)),
            rng,
            np.ones((3, 2)),
            np.zeros(2),
            0.0,
            False,
            False,
        )
        if original is None:
            raise ValueError(
                f"Original sitting reference fails physical geometry checks: {motion}: {audit}"
            )
        original_idx = len(refs)
        refs.append(original)
        pool = []
        # Bound CPU fitting work and share immutable data, never N full trajectory copies.
        originals = max(1, math.ceil(len(env_ids) * cfg["original_fraction"]))
        unique_shapes = min(8, len(env_ids) - originals) if cfg["scale_enabled"] else 0
        for shape in range(unique_shapes):
            for attempt in range(16):
                entry, audit = generate(
                    motion,
                    contact,
                    out / str(len(refs)),
                    rng,
                    np.asarray(cfg["scale_bounds"]),
                    np.zeros(2),
                    0.0,
                    True,
                    False,
                )
                if entry is not None:
                    break
                rejected.append(dict(source=source_id, **audit))
            else:
                print(
                    f"Sitting: shape {shape} rejected; replace the complete geometry/reference pair with original",
                    flush=True,
                )
                pool.append(original_idx)
                continue
            pool.append(len(refs))
            refs.append(entry)
            print(f"Sitting accepted geometry {len(refs) - 1}: {audit}", flush=True)
        rng.shuffle(env_ids)
        for rank, env_id in enumerate(env_ids):
            is_original = rank < originals
            ref_id = (
                original_idx if is_original or not pool else pool[(rank - originals) % len(pool)]
            )
            affine = np.array(refs[ref_id]["matrix"])
            yaw = (
                float(rng.uniform(-cfg["yaw_range"], cfg["yaw_range"]))
                if cfg["pose_enabled"] and not is_original
                else 0.0
            )
            shift = (
                rng.uniform(-np.array(cfg["translation_range"]), np.array(cfg["translation_range"]))
                if cfg["pose_enabled"] and not is_original
                else np.zeros(3)
            )
            rotation = Rotation.from_euler("z", yaw).as_matrix()
            rigid = np.eye(4)
            rigid[:3, :3] = rotation
            rigid[:3, 3] = anchor + shift - rotation @ anchor
            entries[env_id] = dict(
                reference=ref_id,
                source=source_id,
                original=is_original,
                matrix=(rigid @ affine).tolist(),
                yaw=yaw,
                translation=shift.tolist(),
                center=anchor.tolist(),
            )
    result = dict(references=refs, entries=entries, rejected=rejected, seed=cfg["seed"])
    (out / "manifest.json").write_text(json.dumps(result, indent=2))
    print(
        f"Sitting validated {len(refs)} shared references for {len(entries)} environments; rejected {len(rejected)} shape samples",
        flush=True,
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
