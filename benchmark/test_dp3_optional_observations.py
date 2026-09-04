"""Regression coverage for disabled online observation sources."""
import itertools
from types import SimpleNamespace

import pytest
import torch

from ohm.distill.dp3.model.common.normalizer import LinearNormalizer
from ohm.distill.dp3.policy.dp3 import DP3


def adapter(pc=True, robot=False, depth=False):
    normalizer = LinearNormalizer()
    fields = {"proprio": torch.randn(8, 4)}
    if pc:
        fields["observation_pointcloud"] = torch.randn(8, 3)
    if pc and robot:
        fields["synthetic_robot_pointcloud"] = torch.randn(8, 3)
    if depth:
        fields["depth_image"] = torch.randn(8, 3)
    normalizer.fit(fields)
    return SimpleNamespace(
        obs_encoder=SimpleNamespace(
            use_observation_pointcloud=pc, use_robot_pc=pc and robot,
            use_depth=depth, sequence_onehot_dim=0,
        ),
        normalizer=normalizer,
    ), fields


@pytest.mark.parametrize("pc,robot,depth", itertools.product([False, True], repeat=3))
def test_optional_sources_filtered_before_normalization(pc, robot, depth):
    policy, fields = adapter(pc, robot, depth)
    supplied = dict(fields)
    for key in ("observation_pointcloud", "synthetic_robot_pointcloud", "depth_image"):
        supplied.setdefault(key, torch.zeros(8, 3))
    result = DP3._normalize_observations(policy, supplied)
    expected = policy.normalizer.normalize(fields)
    assert result.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(result[key], expected[key])
    assert len(supplied) == 4  # Caller-owned dictionary is not modified.


def test_enabled_source_missing_is_an_error():
    policy, fields = adapter(robot=True)
    del fields["synthetic_robot_pointcloud"]
    with pytest.raises(KeyError, match="Missing enabled.*synthetic_robot_pointcloud"):
        DP3._normalize_observations(policy, fields)


def test_enabled_source_missing_stats_is_not_silently_ignored():
    policy, fields = adapter(robot=True)
    del policy.normalizer.params_dict["synthetic_robot_pointcloud"]
    with pytest.raises(AttributeError, match="synthetic_robot_pointcloud"):
        DP3._normalize_observations(policy, fields)
