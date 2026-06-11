"""Visualization helpers for collected expert rollouts."""

from __future__ import annotations

from ohm.distill.schema import DistillEpisode


def visualize_episode(path: str) -> None:
    import matplotlib.pyplot as plt

    episode = DistillEpisode.load(path)
    figure, axes = plt.subplots(3, 1, sharex=True)
    axes[0].plot(episode.observation)
    axes[0].set_ylabel("observation")
    axes[1].plot(episode.condition)
    axes[1].set_ylabel("condition")
    axes[2].plot(episode.action)
    axes[2].set_ylabel("action")
    axes[2].set_xlabel("step")
    figure.tight_layout()
    plt.show()
