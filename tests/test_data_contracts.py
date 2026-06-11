import tempfile
from pathlib import Path

import numpy as np

from ohm.distill.dataset import DistillDataset
from ohm.distill.schema import DistillEpisode
from ohm.retarget.motion import RobotMotion


def test_distill_episode_round_trip_and_windows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        episode = DistillEpisode(
            observation=np.zeros((20, 10)),
            condition=np.zeros((20, 30)),
            action=np.zeros((20, 29)),
        )
        episode.save(Path(tmp) / "episode.npz")
        dataset = DistillDataset(tmp, horizon=4, condition_offsets=(0, 2, 4))
        assert len(dataset) == 16
        assert dataset[0]["condition"].shape == (3, 30)


def make_motion(frames: int = 10, joints: int = 3, bodies: int = 4) -> RobotMotion:
    joint_pos = np.zeros((frames, joints + 7))
    joint_pos[:, 3] = 1.0
    body_quat = np.zeros((frames, bodies, 4))
    body_quat[..., 0] = 1.0
    return RobotMotion(
        fps=50,
        joint_pos=joint_pos,
        joint_vel=np.zeros((frames, joints + 6)),
        body_pos_w=np.zeros((frames, bodies, 3)),
        body_quat_w=body_quat,
        body_lin_vel_w=np.zeros((frames, bodies, 3)),
        body_ang_vel_w=np.zeros((frames, bodies, 3)),
        joint_names=np.asarray([f"joint_{i}" for i in range(joints)]),
        body_names=np.asarray([f"body_{i}" for i in range(bodies)]),
    )


def test_robot_motion_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = make_motion().save(Path(tmp) / "motion.npz")
        motion = RobotMotion.load(path)
        assert motion.frames == 10
