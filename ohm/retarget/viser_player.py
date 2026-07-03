#!/usr/bin/env python3
# viser_player.py
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import tyro
import viser  # type: ignore[import-not-found]  # pip install viser
import yourdfpy  # type: ignore[import-untyped]  # pip install yourdfpy
from viser.extras import ViserUrdf  # type: ignore[import-not-found]

src_root = Path(__file__).resolve().parent.parent
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))
from ohm.contact_mapping import G1_TRACKED_POINT_SPECS  # noqa: E402
from ohm.retarget.config_types.viser import ViserConfig  # noqa: E402
from ohm.retarget.config_types.data_type import SMPLH_DEMO_JOINTS  # noqa: E402
from ohm.retarget.src.viser_utils import create_motion_control_sliders  # noqa: E402


def _load_contact_data(npz_path: str) -> dict[str, dict[str, np.ndarray]]:
    contacts: dict[str, dict[str, np.ndarray]] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        for source in ("human", "robot"):
            contact_key = f"{source}_contact_keypoint"
            name_key = f"{source}_contact_keypoint_names"
            if contact_key in data and name_key in data:
                contacts[source] = {
                    "contact": np.asarray(data[contact_key], dtype=bool),
                    "names": np.asarray(data[name_key]).astype(str),
                }
    return contacts


def load_npz(npz_path: str, contact_npz: str | None = None):
    with np.load(npz_path, allow_pickle=False) as data:
        if "qpos" in data:
            qpos = np.asarray(data["qpos"])
        elif "joint_pos" in data:
            qpos = np.asarray(data["joint_pos"])
            if "object_pos_w" in data and "object_quat_w" in data:
                qpos = np.concatenate(
                    [qpos, np.asarray(data["object_pos_w"]), np.asarray(data["object_quat_w"])],
                    axis=1,
                )
        else:
            raise KeyError(f"{npz_path} contains neither qpos nor joint_pos")
        fps = int(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30
        human_joints = np.asarray(data["human_joints"]) if "human_joints" in data else None
    contact_data = _load_contact_data(contact_npz or npz_path)
    return qpos, fps, human_joints, contact_data


def _quat_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm([w, x, y, z])
    if norm == 0.0:
        return np.eye(3)
    w, x, y, z = np.asarray([w, x, y, z]) / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _create_tracking_visualization(
    server: viser.ViserServer,
    robot_urdf: yourdfpy.URDF,
    qpos_frame_count: int,
    human_joints: np.ndarray | None,
    contact_data: dict[str, dict[str, np.ndarray]],
    robot_dof: int,
    color_contacts: bool,
):
    human_name_to_index = {name: index for index, name in enumerate(SMPLH_DEMO_JOINTS)}
    tracked_pairs = []
    for spec in G1_TRACKED_POINT_SPECS:
        robot_name = next(
            (name for name in spec.mujoco_body_candidates if name in robot_urdf.link_map),
            None,
        )
        if spec.human_keypoint in human_name_to_index and robot_name is not None:
            tracked_pairs.append((spec.human_keypoint, robot_name))
    if not tracked_pairs:
        raise ValueError("No SMPL-H/G1 tracked-point mapping matches the visualization URDF")

    human_names = [pair[0] for pair in tracked_pairs]
    robot_names = [pair[1] for pair in tracked_pairs]
    human_indices = [human_name_to_index[name] for name in human_names]
    human_color = np.asarray([80, 170, 255], dtype=np.uint8)
    robot_color = np.asarray([50, 210, 90], dtype=np.uint8)
    contact_color = np.asarray([255, 70, 40], dtype=np.uint8)
    robot_points = server.scene.add_point_cloud(
        "/tracked_points/robot",
        points=np.zeros((len(robot_names), 3), dtype=np.float32),
        colors=np.tile(robot_color, (len(robot_names), 1)),
        point_size=0.025,
        point_shape="circle",
        precision="float32",
    )
    human_points = None
    if human_joints is not None:
        human_points = server.scene.add_point_cloud(
            "/tracked_points/human",
            points=np.asarray(human_joints[0, human_indices], dtype=np.float32),
            colors=np.tile(human_color, (len(human_names), 1)),
            point_size=0.025,
            point_shape="circle",
            precision="float32",
        )

    contact_indices: dict[str, dict[str, int]] = {}
    for source, source_data in contact_data.items():
        names = np.asarray(source_data["names"]).astype(str)
        contact_indices[source] = {name: index for index, name in enumerate(names)}
    state = {"color_contacts": color_contacts, "last_frame": 0, "last_qpos": None}

    def _source_frame(frame_index: int, source_frames: int) -> int:
        if qpos_frame_count <= 1 or source_frames <= 1:
            return 0
        return int(round(frame_index * (source_frames - 1) / (qpos_frame_count - 1)))

    def _active(source: str, names: list[str], frame_index: int) -> np.ndarray:
        active = np.zeros(len(names), dtype=bool)
        if not state["color_contacts"] or source not in contact_data:
            return active
        source_contacts = np.asarray(contact_data[source]["contact"], dtype=bool)
        contact_frame = _source_frame(frame_index, source_contacts.shape[0])
        for output_index, name in enumerate(names):
            contact_index = contact_indices[source].get(name)
            if contact_index is not None:
                active[output_index] = source_contacts[contact_frame, contact_index].any()
        return active

    def update_tracking(frame_index: int, qpos: np.ndarray) -> None:
        frame_index = int(np.clip(frame_index, 0, qpos_frame_count - 1))
        state["last_frame"] = frame_index
        state["last_qpos"] = np.asarray(qpos).copy()
        joints = np.asarray(qpos[7 : 7 + robot_dof])
        robot_urdf.update_cfg(joints)
        root_rotation = _quat_wxyz_to_matrix(qpos[3:7])
        root_position = np.asarray(qpos[0:3])
        robot_positions = np.stack(
            [
                root_rotation @ robot_urdf.get_transform(name, robot_urdf.base_link)[:3, 3]
                + root_position
                for name in robot_names
            ],
            axis=0,
        ).astype(np.float32)
        robot_colors = np.tile(robot_color, (len(robot_names), 1))
        robot_colors[_active("robot", human_names, frame_index)] = contact_color
        robot_points.points = robot_positions
        robot_points.colors = robot_colors

        if human_points is not None and human_joints is not None:
            human_frame = _source_frame(frame_index, human_joints.shape[0])
            human_colors = np.tile(human_color, (len(human_names), 1))
            human_colors[_active("human", human_names, frame_index)] = contact_color
            human_points.points = np.asarray(human_joints[human_frame, human_indices], dtype=np.float32)
            human_points.colors = human_colors

    handles = [robot_points] + ([] if human_points is None else [human_points])
    return handles, update_tracking, state, tracked_pairs


def make_player(
    config: ViserConfig,
    qpos: np.ndarray,
    fps: int | None = None,
    human_joints: np.ndarray | None = None,
    contact_data: dict[str, dict[str, np.ndarray]] | None = None,
):
    """
    qpos layout (MuJoCo order):
      [0:3]   robot base position (xyz)
      [3:7]   robot base quat (wxyz)
      [7:7+R] robot joint positions (R = actuated dof)
      [end-7:end-4] (optional) object position (xyz)
      [end-4:end]   (optional) object quat (wxyz)

    We'll infer R from the robot URDF's actuated joints in ViserUrdf.
    """
    server = viser.ViserServer()

    # Root frames
    robot_root = server.scene.add_frame("/robot", show_axes=False)
    object_root = server.scene.add_frame("/object", show_axes=False)

    # URDFs (using yourdfpy so meshes show up)
    robot_urdf_y = yourdfpy.URDF.load(config.robot_urdf, load_meshes=True, build_scene_graph=True)
    vr = ViserUrdf(server, urdf_or_path=robot_urdf_y, root_node_name="/robot")

    vo = None
    if config.object_urdf:
        object_urdf_y = yourdfpy.URDF.load(config.object_urdf, load_meshes=True, build_scene_graph=True)
        vo = ViserUrdf(server, urdf_or_path=object_urdf_y, root_node_name="/object")

    # A tiny grid
    server.scene.add_grid("/grid", width=config.grid_width, height=config.grid_height, position=(0.0, 0.0, 0.0))

    # Figure robot DOF from actuated limits in ViserUrdf
    joint_limits = vr.get_actuated_joint_limits()
    robot_dof = len(joint_limits)

    contact_data = contact_data or {}
    if config.vis_contact and not contact_data:
        raise ValueError(
            "vis_contact=True but no processed contact annotations were found; "
            "set --contact-npz to the converted result"
        )
    tracked_points, tracking_callback, tracking_state, tracked_pairs = _create_tracking_visualization(
        server,
        robot_urdf_y,
        len(qpos),
        human_joints,
        contact_data,
        robot_dof,
        color_contacts=config.vis_contact,
    )

    # Use fps from config if not provided, otherwise use the one from npz file
    actual_fps = fps if fps is not None else config.fps

    # Set initial mesh visibility
    vr.show_visual = config.show_meshes
    if vo is not None:
        vo.show_visual = config.show_meshes

    # ---------- Additional GUI controls (mesh visibility) ----------
    with server.gui.add_folder("Display"):
        show_meshes_cb = server.gui.add_checkbox("Show meshes", initial_value=config.show_meshes)
        show_tracking_cb = server.gui.add_checkbox("Show tracked points", initial_value=True)
        color_contacts_cb = server.gui.add_checkbox("Color contacts", initial_value=config.vis_contact)

    @show_meshes_cb.on_update
    def _(_):
        vr.show_visual = bool(show_meshes_cb.value)
        if vo is not None:
            vo.show_visual = bool(show_meshes_cb.value)

    @show_tracking_cb.on_update
    def _(_):
        for handle in tracked_points:
            handle.visible = bool(show_tracking_cb.value)

    @color_contacts_cb.on_update
    def _(_):
        tracking_state["color_contacts"] = bool(color_contacts_cb.value)
        if tracking_state["last_qpos"] is not None:
            tracking_callback(
                int(tracking_state["last_frame"]),
                np.asarray(tracking_state["last_qpos"]),
            )

    # ---------- Use reusable motion control sliders from viser_utils ----------
    create_motion_control_sliders(
        server=server,
        viser_robot=vr,
        robot_base_frame=robot_root,
        motion_sequence=qpos,
        robot_dof=robot_dof,
        viser_object=vo if config.assume_object_in_qpos else None,
        object_base_frame=object_root if config.assume_object_in_qpos else None,
        contains_object_in_qpos=config.assume_object_in_qpos,
        initial_fps=actual_fps,
        initial_interp_mult=config.visual_fps_multiplier,
        loop=config.loop,
        frame_callback=tracking_callback,
    )
    n_frames = int(qpos.shape[0])
    print(
        f"[viser_player] Loaded {n_frames} frames | robot_dof={robot_dof} | "
        f"object={'yes' if (config.object_urdf and config.assume_object_in_qpos) else 'no'}"
    )
    print(
        f"[viser_player] Tracked point pairs={len(tracked_pairs)} | "
        f"human={'yes' if human_joints is not None else 'no'} | contact_colors={config.vis_contact}"
    )
    print("Open the viewer URL printed above. Close the process (Ctrl+C) to exit.")
    return server


def main(cfg: ViserConfig) -> None:
    """Main function for viser player."""
    qpos, fps, human_joints, contact_data = load_npz(cfg.qpos_npz, cfg.contact_npz)
    make_player(
        config=cfg,
        qpos=qpos,
        fps=fps,
        human_joints=human_joints,
        contact_data=contact_data,
    )

    # keep process alive
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    cfg = tyro.cli(ViserConfig)
    main(cfg)
