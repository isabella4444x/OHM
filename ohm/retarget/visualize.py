"""Lightweight visualization for OHM robot motions."""

from __future__ import annotations

from ohm.retarget.motion import RobotMotion


def visualize_motion(path: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    motion = RobotMotion.load(path)
    figure = plt.figure()
    axis = figure.add_subplot(projection="3d")
    points = axis.scatter([], [], [])
    all_positions = motion.body_pos_w
    mins = all_positions.min(axis=(0, 1))
    maxs = all_positions.max(axis=(0, 1))
    axis.set(xlim=(mins[0], maxs[0]), ylim=(mins[1], maxs[1]), zlim=(mins[2], maxs[2]))

    def update(frame: int):
        position = motion.body_pos_w[frame]
        points._offsets3d = (position[:, 0], position[:, 1], position[:, 2])
        return (points,)

    FuncAnimation(figure, update, frames=motion.frames, interval=1000 / motion.fps, blit=False)
    plt.show()
