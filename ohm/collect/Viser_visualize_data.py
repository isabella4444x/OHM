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
    from ohm.collect.schema import RawRolloutEpisode, iter_rollout_tar
except ModuleNotFoundError:
    from ohm.collect.schema import RawRolloutEpisode, iter_rollout_tar


def _wxyz(quaternion_xyzw: np.ndarray) -> np.ndarray:
    return quaternion_xyzw[[3, 0, 1, 2]]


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

        with self.server.gui.add_folder("Playback"):
            self.episode_slider = self.server.gui.add_slider(
                "Trajectory", min=0, max=len(episodes) - 1, step=1, initial_value=self.episode_index
            )
            self.frame_slider = self.server.gui.add_slider(
                "Frame", min=0, max=self._length() - 1, step=1, initial_value=0
            )
            self.align_xy_checkbox = self.server.gui.add_checkbox("Align XY To Origin", initial_value=True)
            self.pause_button = self.server.gui.add_button("Pause / Resume")
            self.fps_slider = self.server.gui.add_slider(
                "FPS", min=1, max=120, step=1, initial_value=fps
            )
            self.info = self.server.gui.add_text("Info", initial_value="")

        self.episode_slider.on_update(self._on_episode)
        self.frame_slider.on_update(self._on_frame)
        self.align_xy_checkbox.on_update(self._on_frame)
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

        reason = episode.metadata.get("termination_reason", "unknown")
        self.info.value = (
            f"trajectory={self.episode_index}/{len(self.episodes) - 1} frame={frame}/{self._length() - 1} "
            f"length={self._length()} end={reason}"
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
    parser.add_argument("input", help="Raw data.tar or its containing directory")
    parser.add_argument("--robot-urdf", required=True)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--trajectory", type=int, default=0, help="Initial trajectory index to open")
    args = parser.parse_args()

    input_path = Path(args.input)
    tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    RolloutReplay(list(iter_rollout_tar(tar_path)), args.robot_urdf, args.fps, args.trajectory).run()


if __name__ == "__main__":
    main()
