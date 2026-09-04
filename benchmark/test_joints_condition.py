"""CPU regression tests for both layouts and the unified hindsight switch."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ohm.collect.process import _build_proprio, _build_motion_condition, process_episode, _ProcessedTarWriter
from ohm.collect.schema import RawRolloutEpisode, RolloutTarWriter, iter_rollout_tar
from ohm.distill.dp3.joints_condition import build_joint_motion_condition
from ohm.distill.dp3.dataset.ohm_dataset import OHMDP3Dataset
from ohm.distill.dagger.state import PolicyStateBuilder, align_online_actual_object_condition


@pytest.fixture
def state():
    names = ['torso_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link',
             'left_ankle_roll_link', 'right_ankle_roll_link']
    t = 32
    pos = np.arange(t * 5 * 3, dtype=np.float32).reshape(t, 5, 3) / 100
    quat = np.zeros((t, 5, 4), np.float32)
    quat[..., 3] = 1
    q = np.arange(t * 29, dtype=np.float32).reshape(t, 29) / 100
    channels = dict(robot_body_pos_w=pos, robot_body_quat_w=quat,
                    robot_joint_pos=q, robot_joint_vel=q + 2,
                    reference_body_pos_w=pos + 10, reference_body_quat_w=quat,
                    reference_joint_pos=q + 20, reference_joint_vel=q + 30,
                    robot_torso_ang_vel_w=np.ones((t, 3), np.float32),
                    previous_action=q + 40)
    metadata = dict(body_names=names, tracked_body_names=names)
    camera = np.zeros((t, 7), np.float32)
    camera[:, 6] = 1
    return channels, metadata, camera


def test_proprio_is_actual_and_removes_only_endpoints(state):
    c, m, cam = state
    old, _ = _build_proprio(c, m, cam, with_base=True, include_vel=True, include_prev=True)
    new, layout = _build_proprio(c, m, cam, with_base=True, include_vel=True, include_prev=True,
                               use_joints_condition=True)
    assert old.shape == (32, 128) and new.shape == (32, 100)
    np.testing.assert_array_equal(new, np.concatenate([old[:, :7], old[:, 35:]], axis=-1))
    assert layout['slices']['robot_joint_vel'] == [39, 68]


@pytest.mark.parametrize('actual', [False, True])
def test_motion_source_and_same_time(state, actual):
    c, m, cam = state
    values, _ = _build_motion_condition(c, m, cam, with_base=True,
                                        use_joints_condition=True, use_actual_condition=actual)
    prefix = 'robot' if actual else 'reference'
    assert values.shape == (32, 65)
    np.testing.assert_array_equal(values[:, :3], c[prefix + '_body_pos_w'][:, 0])
    np.testing.assert_array_equal(values[:, 7:36], c[prefix + '_joint_pos'])
    np.testing.assert_array_equal(values[:, 36:], c[prefix + '_joint_vel'])
    aligned = align_online_actual_object_condition(
        dict(motion_condition=values, condition_pointcloud=np.arange(32)[:, None, None]), timestep_offset=1)
    np.testing.assert_array_equal(aligned['motion_condition'], values[:-1])
    assert aligned['condition_pointcloud'][0, 0, 0] == 1


def test_online_actual_builder_matches_process(state):
    c, m, _ = state
    sim = SimpleNamespace(_rigid_body_pos=torch.from_numpy(c['robot_body_pos_w']),
                          _rigid_body_rot=torch.from_numpy(c['robot_body_quat_w']),
                          dof_pos=torch.from_numpy(c['robot_joint_pos']),
                          dof_vel=torch.from_numpy(c['robot_joint_vel']), body_names=m['body_names'])
    motion = SimpleNamespace(motion_cfg=SimpleNamespace(body_names_to_track=m['tracked_body_names']))
    env = SimpleNamespace(simulator=sim, device='cpu', command_manager=SimpleNamespace(get_state=lambda _: motion))
    builder = PolicyStateBuilder.__new__(PolicyStateBuilder)
    builder.env = env
    expected, _ = build_joint_motion_condition(c, m, actual=True)
    np.testing.assert_array_equal(builder.build_actual_motion_condition().numpy(), expected)


def config():
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    directory = str(Path(__file__).resolve().parents[1] / 'ohm/distill/dp3/config')
    with initialize_config_dir(version_base=None, config_dir=directory):
        return compose(config_name='train_ohm_dp3_joint_condition')


@pytest.mark.parametrize('pc,depth', [(True, False), (False, True), (True, True)])
def test_policy_loss_backward_and_predict(pc, depth):
    torch.set_num_threads(2)
    cfg = config()
    assert cfg.horizon == 12 and cfg.n_prio_steps == 6
    cfg.task.use_observation_pointcloud = pc
    cfg.task.use_depth = depth
    cfg.task.shape_meta.obs.observation_pointcloud.shape = [16, 3]
    cfg.task.shape_meta.cond.condition_pointcloud.shape = [16, 3]
    cfg.policy.down_dims = [32, 64, 128]
    cfg.policy.encoder_output_dim = 32
    cfg.policy.diffusion_step_embed_dim = 32
    cfg.policy.num_inference_steps = 2
    model = instantiate(cfg.policy)
    b, h = 2, 12
    obs = {'proprio': torch.randn(b, 6, 100)}
    if pc:
        obs['observation_pointcloud'] = torch.randn(b, 2, 16, 3)
    if depth:
        obs['depth_image'] = torch.rand(b, 2, 1, 18, 32)
    cond = dict(motion_condition=torch.randn(b, h, 65), condition_pointcloud=torch.randn(b, h, 16, 3))
    future = {k: v[:, :2].clone() for k, v in cond.items()}
    actions = torch.randn(b, h, 29)
    from ohm.distill.dp3.model.common.normalizer import LinearNormalizer
    normalizer = LinearNormalizer()
    normalizer.fit({**obs, **cond, 'action': actions})
    model.set_normalizer(normalizer)
    model.train()
    loss, _ = model.compute_loss(dict(obs=obs, cond=cond, future_cond=future, action=actions))
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with torch.no_grad():
        result = model.predict_action(obs, cond, future)
    assert result['action_pred'].shape == (b, 12, 29)
    assert result['action'].shape == (b, 1, 29)


def test_real_raw_process_dataset_roundtrip(tmp_path):
    path = os.environ.get('OHM_JOINTS_TEST_RAW')
    if not path:
        pytest.skip('Set OHM_JOINTS_TEST_RAW for real-data integration test')
    raw_full = next(iter_rollout_tar(path))
    raw = RawRolloutEpisode({k: v[:32] for k, v in raw_full.channels.items()}, raw_full.metadata)
    kwargs = dict(with_base=True, include_vel=True, include_prev=True, pc_frame='cam',
                  use_depth=True,
                  relative_pose_to_base=True, use_synthetic_robot_pointcloud=False,
                  object_mesh_paths=('assets/objects/largebox/largebox_pc.npz',), num_condition_points=32)
    for actual in (False, True):
        old, old_meta = process_episode(raw, **kwargs, use_actual_condition=actual)
        new, meta = process_episode(raw, **kwargs, use_actual_condition=actual, use_joints_condition=True)
        for field in ('actions', 'condition_pointcloud', 'observation_pointcloud', 'depth_image'):
            np.testing.assert_array_equal(old[field], new[field])
        np.testing.assert_array_equal(new['proprio'], np.concatenate([old['proprio'][:, :7], old['proprio'][:, 35:]], axis=-1))
        prefix = 'robot' if actual else 'reference'
        np.testing.assert_array_equal(new['motion_condition'][:, 7:36], raw.channels[prefix + '_joint_pos'][:len(new['actions'])])
        tar_path = tmp_path / f'{actual}.tar'
        writer = _ProcessedTarWriter(tar_path)
        writer.write('trajectory_000000', new, meta)
        writer.close(meta)
        ds = OHMDP3Dataset(str(tar_path), horizon=12, n_obs_steps=2, n_prio_steps=6,
                          future_cond_offsets=[12, 24], pad_before=1, pad_after=0,
                          use_synthetic_robot_pointcloud=False, expected_with_base=True,
                          expected_include_vel=True, expected_include_prev=True,
                          expected_use_joints_condition=True, expected_use_actual_condition=actual,
                          expected_relative_pose_to_base=True, expected_pc_frame='cam', val_ratio=0)
        batch = ds[1]
        assert batch['obs']['proprio'].shape == (6, 100)
        assert batch['cond']['motion_condition'].shape == (12, 65)
        assert batch['future_cond']['motion_condition'].shape == (2, 65)
        ds.get_normalizer()
        with pytest.raises(ValueError, match='layout mismatch'):
            OHMDP3Dataset(str(tar_path), horizon=12, pad_before=1, pad_after=0,
                          use_synthetic_robot_pointcloud=False, expected_with_base=True)
    # Exercise the public CLI and its dataset-level metadata, not only helpers.
    writer = RolloutTarWriter(tmp_path / 'raw')
    writer.write(raw)
    raw_path = writer.close(raw.metadata)
    cli_path = tmp_path / 'cli.tar'
    subprocess.run([sys.executable, '-m', 'ohm.collect.process', '--input', str(raw_path),
                    '--output', str(cli_path), '--use_joints_condition', 'True',
                    '--use_actual_condition', 'True', '--with-base', 'True',
                    '--relative-pose-to-base', 'True', '--include-vel', '--include-prev',
                    '--no-use-synthetic-robot-pointcloud', '--min-epi-len', '1',
                    '--anonymize-source-routing', '--use-depth',
                    '--object-pointcloud-path', 'assets/objects/largebox/largebox_pc.npz',
                    '--num-condition-points', '32'], check=True, capture_output=True, text=True)
    cfg = config()
    cfg.task.use_depth = True
    cfg.task.dataset.shard_pattern = [str(cli_path)]
    cfg.task.dataset.cache_dir = str(tmp_path / 'cli-cache')
    ds = instantiate(cfg.task.dataset)
    assert ds[0]['obs']['proprio'].shape == (6, 100)
