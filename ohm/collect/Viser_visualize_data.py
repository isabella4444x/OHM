"""Visualize collected expert trajectories with Viser."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf

try:
    from ohm.collect.schema import ProcessedDistillEpisode, RawRolloutEpisode, iter_rollout_tar
except ModuleNotFoundError:
    from ohm.collect.schema import ProcessedDistillEpisode, RawRolloutEpisode, iter_rollout_tar


def _wxyz(quaternion_xyzw: np.ndarray) -> np.ndarray:
    return quaternion_xyzw[[3, 0, 1, 2]]


def _quat_xyzw_to_matrix(quaternion_xyzw: np.ndarray) -> np.ndarray:
    quat = quaternion_xyzw.astype(np.float32, copy=False)
    quat = quat / max(float(np.linalg.norm(quat)), 1e-8)
    x, y, z, w = quat
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _camera_points_to_env(points: np.ndarray, camera_pose: np.ndarray | None) -> np.ndarray:
    if camera_pose is None:
        return points
    rotation = _quat_xyzw_to_matrix(camera_pose[3:7])
    return points @ rotation.T + camera_pose[:3]


def _sensor_pose_for_frame(channels: dict[str, np.ndarray], frame: int) -> np.ndarray | None:
    # Prefer the pose reported by the ray-caster itself. The ego_sensor_* pair
    # is retained as a fallback for older collections.
    camera_pose = channels.get("ego_camera_pose")
    if camera_pose is None:
        camera_pose = channels.get("camera_pose")
    if camera_pose is not None:
        return camera_pose[frame]
    sensor_pos = channels.get("ego_sensor_pos_w")
    sensor_quat = channels.get("ego_sensor_quat_w")
    if sensor_pos is not None and sensor_quat is not None:
        return np.concatenate([sensor_pos[frame], sensor_quat[frame]], axis=0)
    return None


def _restore_processed_channels(processed: ProcessedDistillEpisode) -> RawRolloutEpisode:
    metadata = dict(processed.metadata)
    channel_groups = {
        "observation": processed.observation,
        "condition": processed.condition,
        "action": processed.action,
    }
    channels: dict[str, np.ndarray] = {}
    for group_name, array in channel_groups.items():
        slices = metadata.get(f"{group_name}_slices", {})
        shapes = metadata.get(f"{group_name}_shapes", {})
        for field, field_slice in slices.items():
            if field not in shapes:
                continue
            start, end = field_slice
            field_shape = tuple(int(value) for value in shapes[field])
            channels[field] = array[:, start:end].reshape((array.shape[0], *field_shape))

    if "action_field" in metadata and "action" in metadata.get("action_slices", {}):
        channels.setdefault(metadata["action_field"], channels.get("action"))
    return RawRolloutEpisode(channels={k: v for k, v in channels.items() if v is not None}, metadata=metadata)


def _load_episodes(input_path: Path) -> list[RawRolloutEpisode]:
    tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    if tar_path.is_file() and tar_path.suffix == ".tar":
        return list(iter_rollout_tar(tar_path))

    if input_path.is_file() and input_path.suffix == ".npz":
        return [_restore_processed_channels(ProcessedDistillEpisode.load(input_path))]

    processed_paths = sorted(input_path.glob("trajectory_*.npz"))
    if processed_paths:
        return [_restore_processed_channels(ProcessedDistillEpisode.load(path)) for path in processed_paths]

    raise FileNotFoundError(f"No raw data.tar or processed trajectory_*.npz found at {input_path}")


class RolloutReplay:
    def __init__(self, episodes: list[RawRolloutEpisode], robot_urdf: str, fps: int, initial_trajectory: int = 0):
        if not episodes:
            raise ValueError("No trajectories found")
        self.episodes = episodes
        self.fps = fps
        self.episode_index = int(np.clip(initial_trajectory, 0, len(episodes) - 1))
        self.frame_index = 0
        self.paused = False

        self.server = viser.ViserServer()
        robot = yourdfpy.URDF.load(robot_urdf, load_meshes=True, build_scene_graph=True)
        self.robot_root = self.server.scene.add_frame("/robot", show_axes=False)
        self.robot = ViserUrdf(self.server, urdf_or_path=robot, root_node_name="/robot")
        self.server.scene.add_grid("/grid", width=8.0, height=8.0)
        self.camera_frame = self.server.scene.add_frame(
            "/camera/frame",
            show_axes=True,
            axes_length=0.25,
            axes_radius=0.008,
        )
        # Viser's frustum uses OpenCV axes (+Z forward, +X right, +Y down),
        # while the ray-caster point cloud uses +X forward, +Y left, +Z up.
        self.camera_frustum = self.server.scene.add_camera_frustum(
            "/camera/frame/frustum",
            fov=np.deg2rad(58.0),
            aspect=480.0 / 640.0,
            scale=0.22,
            line_width=3.0,
            color=(255, 220, 40),
            wxyz=(0.5, -0.5, 0.5, -0.5),
        )
        self.camera_frame_pointcloud = self.server.scene.add_point_cloud(
            "/camera/frame/observation_pointcloud",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.008,
            visible=False,
        )

        self.actual_bodies = self.server.scene.add_point_cloud(
            "/tracking/actual",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.035,
        )
        self.reference_bodies = self.server.scene.add_point_cloud(
            "/tracking/reference",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.035,
        )
        self.observation_pointcloud = self.server.scene.add_point_cloud(
            "/pc/observation_pointcloud",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.01,
        )
        self.condition_object_pointcloud = self.server.scene.add_point_cloud(
            "/pc/condition_object_pointcloud",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.012,
        )
        self.condition_terrain_pointcloud = self.server.scene.add_point_cloud(
            "/pc/condition_terrain_pointcloud",
            points=np.zeros((0, 3)),
            colors=np.zeros((0, 3), dtype=np.uint8),
            point_size=0.01,
        )

        with self.server.gui.add_folder("Playback"):
            self.episode_slider = self.server.gui.add_slider(
                "Trajectory", min=0, max=len(episodes) - 1, step=1, initial_value=self.episode_index
            )
            self.frame_slider = self.server.gui.add_slider(
                "Frame", min=0, max=self._length() - 1, step=1, initial_value=0
            )
            self.align_xy_checkbox = self.server.gui.add_checkbox("Align XY To Origin", initial_value=True)
            self.transform_camera_pc_checkbox = self.server.gui.add_checkbox(
                "Transform Camera PC", initial_value=True
            )
            self.show_camera_frame_pc_checkbox = self.server.gui.add_checkbox(
                "Show Camera-frame PC", initial_value=False
            )
            self.pause_button = self.server.gui.add_button("Pause / Resume")
            self.fps_slider = self.server.gui.add_slider(
                "FPS", min=1, max=120, step=1, initial_value=fps
            )
            self.info = self.server.gui.add_text("Info", initial_value="")

        self.episode_slider.on_update(self._on_episode)
        self.frame_slider.on_update(self._on_frame)
        self.align_xy_checkbox.on_update(self._on_frame)
        self.transform_camera_pc_checkbox.on_update(self._on_frame)
        self.show_camera_frame_pc_checkbox.on_update(self._on_frame)
        self.pause_button.on_click(self._on_pause)
        self._update_frame()

    def _episode(self) -> RawRolloutEpisode:
        return self.episodes[self.episode_index]

    def _length(self) -> int:
        return next(iter(self._episode().channels.values())).shape[0]

    def _on_episode(self, _) -> None:
        self.episode_index = int(self.episode_slider.value)
        self.frame_index = 0
        self.frame_slider.max = self._length() - 1
        self.frame_slider.value = 0
        self._update_frame()

    def _on_frame(self, _) -> None:
        self.frame_index = int(self.frame_slider.value)
        self._update_frame()

    def _on_pause(self, _) -> None:
        self.paused = not self.paused

    def _episode_xy_offset(self) -> np.ndarray:
        channels = self._episode().channels
        offset = np.zeros(3, dtype=np.float32)

        root_state = channels.get("robot_root_state")
        if root_state is not None:
            offset[:2] = root_state[0, :2]
            return offset

        actual_body_pos = channels.get("reference_robot_body_pos_w")
        if actual_body_pos is not None and actual_body_pos.shape[1] > 0:
            offset[:2] = actual_body_pos[0, 0, :2]
        return offset

    def _update_frame(self) -> None:
        episode = self._episode()
        channels = episode.channels
        frame = min(self.frame_index, self._length() - 1)
        xy_offset = self._episode_xy_offset() if self.align_xy_checkbox.value else np.zeros(3, dtype=np.float32)

        root_state = channels.get("robot_root_state")
        if root_state is not None:
            root_position = root_state[frame, :3].copy()
            root_position[:2] -= xy_offset[:2]
            self.robot_root.position = root_position
            self.robot_root.wxyz = _wxyz(root_state[frame, 3:7])
        else:
            actual_body_pos = channels["reference_robot_body_pos_w"]
            actual_body_quat = channels["reference_robot_body_quat_w"]
            root_position = actual_body_pos[frame, 0].copy()
            root_position[:2] -= xy_offset[:2]
            self.robot_root.position = root_position
            self.robot_root.wxyz = _wxyz(actual_body_quat[frame, 0])
        self.robot.update_cfg(channels["robot_joint_pos"][frame])

        actual = channels.get("reference_robot_body_pos_w")
        reference = channels.get("reference_body_pos_w")
        if actual is not None:
            actual_points = actual[frame].copy()
            actual_points[..., :2] -= xy_offset[:2]
            self.actual_bodies.points = actual_points
            self.actual_bodies.colors = np.tile(np.array([[80, 170, 255]], np.uint8), (actual.shape[1], 1))
        if reference is not None:
            reference_points = reference[frame].copy()
            reference_points[..., :2] -= xy_offset[:2]
            self.reference_bodies.points = reference_points
            self.reference_bodies.colors = np.tile(
                np.array([[255, 150, 60]], np.uint8), (reference.shape[1], 1)
            )

        observation_pointcloud = channels.get("observation_pointcloud")
        sensor_pose = _sensor_pose_for_frame(channels, frame)
        if sensor_pose is not None:
            camera_position = sensor_pose[:3].copy()
            camera_position[:2] -= xy_offset[:2]
            self.camera_frame.position = camera_position
            self.camera_frame.wxyz = _wxyz(sensor_pose[3:7])
            self.camera_frame.visible = True
            self.camera_frustum.visible = True
        else:
            self.camera_frame.visible = False
            self.camera_frustum.visible = False
        self.camera_frame_pointcloud.visible = bool(self.show_camera_frame_pc_checkbox.value)

        if observation_pointcloud is not None:
            points = observation_pointcloud[frame].reshape(-1, 3).copy()
            valid = np.isfinite(points).all(axis=-1) & (np.linalg.norm(points, axis=-1) > 1e-6)
            points = points[valid]
            self.camera_frame_pointcloud.points = points
            self.camera_frame_pointcloud.colors = np.tile(
                np.array([[80, 210, 255]], np.uint8), (points.shape[0], 1)
            )
            if self.transform_camera_pc_checkbox.value:
                points = _camera_points_to_env(points, sensor_pose)
            points[..., :2] -= xy_offset[:2]
            self.observation_pointcloud.points = points
            self.observation_pointcloud.colors = np.tile(
                np.array([[70, 220, 120]], np.uint8), (points.shape[0], 1)
            )

        condition_object_pointcloud = channels.get("condition_object_pointcloud")
        if condition_object_pointcloud is not None:
            points = condition_object_pointcloud[frame].reshape(-1, 3).copy()
            valid = np.isfinite(points).all(axis=-1) & (np.linalg.norm(points, axis=-1) > 1e-6)
            points = points[valid]
            points[..., :2] -= xy_offset[:2]
            self.condition_object_pointcloud.points = points
            self.condition_object_pointcloud.colors = np.tile(
                np.array([[190, 90, 255]], np.uint8), (points.shape[0], 1)
            )

        condition_terrain_pointcloud = channels.get("condition_terrain_pointcloud")
        if condition_terrain_pointcloud is not None:
            points = condition_terrain_pointcloud[frame].reshape(-1, 3).copy()
            valid = np.isfinite(points).all(axis=-1) & (np.linalg.norm(points, axis=-1) > 1e-6)
            points = points[valid]
            points[..., :2] -= xy_offset[:2]
            self.condition_terrain_pointcloud.points = points
            self.condition_terrain_pointcloud.colors = np.tile(
                np.array([[190, 135, 70]], np.uint8), (points.shape[0], 1)
            )

        reason = episode.metadata.get("termination_reason", "unknown")
        camera_info = "camera=missing"
        if sensor_pose is not None:
            camera_info = "camera=({:.3f}, {:.3f}, {:.3f})".format(*sensor_pose[:3])
        self.info.value = (
            f"trajectory={self.episode_index}/{len(self.episodes) - 1} frame={frame}/{self._length() - 1} "
            f"length={self._length()} end={reason} {camera_info}"
        )

    def run(self) -> None:
        while True:
            if not self.paused:
                self.frame_index = (self.frame_index + 1) % self._length()
                self.frame_slider.value = self.frame_index
                self._update_frame()
            time.sleep(1.0 / max(1, int(self.fps_slider.value)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize collected expert trajectories with Viser")
    parser.add_argument("input", help="Raw data.tar, processed trajectory_*.npz, or containing directory")
    parser.add_argument("--robot-urdf", required=True)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--trajectory", type=int, default=0, help="Initial trajectory index to open")
    args = parser.parse_args()

    input_path = Path(args.input)
    RolloutReplay(_load_episodes(input_path), args.robot_urdf, args.fps, args.trajectory).run()


if __name__ == "__main__":
    main()
