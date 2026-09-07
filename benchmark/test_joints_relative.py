"""Window-relative joints: source compatibility, geometry and policy parity."""
import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ohm.distill.dp3.joints_condition import relative_joint_inputs
from ohm.distill.dp3.dataset.ohm_dataset import OHMDP3Dataset
from ohm.distill.dp3.model.common.normalizer import LinearNormalizer


def raw_inputs(batch=2, horizon=8, history=6, device='cpu'):
    obs = {'proprio': torch.randn(batch, history, 100, device=device),
           'observation_pointcloud': torch.randn(batch, 2, 16, 3, device=device),
           'depth_image': torch.rand(batch, 2, 1, 18, 32, device=device)}
    obs['proprio'][..., 3:7] = torch.tensor([0., 0., 0., 1.], device=device)
    motion = torch.randn(batch, horizon, 65, device=device)
    motion[..., 3:7] = torch.tensor([0., 0., 0., 1.], device=device)
    cond = dict(motion_condition=motion, condition_pointcloud=torch.randn(batch, horizon, 16, 3, device=device))
    future = {k: v[:, -2:].clone() for k, v in cond.items()}
    return obs, cond, future


def test_anchor_geometry_and_no_pose_leak():
    obs, cond, future = raw_inputs()
    # Reference yaw90, actual current yaw180. Earlier actual frames identity.
    q90 = torch.tensor([0., 0., 2**-.5, 2**-.5])
    cond['motion_condition'][..., 3:7] = q90
    future['motion_condition'][..., 3:7] = q90
    obs['proprio'][:, -1, 3:7] = torch.tensor([0., 0., 1., 0.])
    cond['motion_condition'][..., :3] = torch.tensor([10., 20., 30.])
    cond['motion_condition'][:, 1, :3] += torch.tensor([1., 0., 0.])
    future['motion_condition'][..., :3] = torch.tensor([12., 20., 30.])
    before = copy.deepcopy((obs, cond, future))
    o, c, f = relative_joint_inputs(obs, cond, future)
    assert o['proprio'].shape == (2, 6, 93)
    assert c['motion_condition'].shape == (2, 8, 67)
    torch.testing.assert_close(c['motion_condition'][:, 0, :3], torch.zeros(2, 3))
    torch.testing.assert_close(c['motion_condition'][:, 1, :3], torch.tensor([[0., -1., 0.]]).expand(2, -1), atol=1e-5, rtol=0)
    torch.testing.assert_close(f['motion_condition'][..., :3], torch.tensor([0., -2., 0.]).expand(2, 2, 3), atol=1e-5, rtol=0)
    torch.testing.assert_close(c['motion_condition'][..., 3:9], torch.tensor([0., -1., 0., 0., 0., 1.]).expand(2, 8, 6), atol=1e-5, rtol=0)
    torch.testing.assert_close(o['proprio'], obs['proprio'][..., 7:])
    torch.testing.assert_close(c['motion_condition'][..., 9:], cond['motion_condition'][..., 7:])
    assert c['condition_pointcloud'] is cond['condition_pointcloud']
    assert f['condition_pointcloud'] is future['condition_pointcloud']
    for a, b in zip((obs, cond, future), before):
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    # Quaternion double cover must not alter the result.
    obs['proprio'][..., 3:7] *= -1
    cond['motion_condition'][..., 3:7] *= -1
    _, c2, _ = relative_joint_inputs(obs, cond, future)
    torch.testing.assert_close(c['motion_condition'], c2['motion_condition'])


def test_numpy_and_torch_parity_and_bad_quaternion():
    obs, cond, future = raw_inputs()
    expected = relative_joint_inputs(obs, cond, future)
    arrays = [{k: v[0].numpy() for k, v in d.items()} for d in (obs, cond, future)]
    actual = relative_joint_inputs(*arrays)
    for a, b in zip(actual, expected):
        for key in a:
            np.testing.assert_allclose(a[key], b[key][0].numpy(), atol=1e-6)
    obs['proprio'][:, -1, 3:7] = 0
    with pytest.raises(ValueError, match='Invalid torso quaternion'):
        relative_joint_inputs(obs, cond, future)


def make_config(pc=True, depth=False):
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    directory = str(Path(__file__).resolve().parents[1] / 'ohm/distill/dp3/config')
    with initialize_config_dir(version_base=None, config_dir=directory):
        cfg = compose(config_name='train_ohm_dp3_joint_relative')
    cfg.n_prio_steps = 6
    cfg.task.use_observation_pointcloud = pc
    cfg.task.use_depth = depth
    cfg.task.shape_meta.obs.observation_pointcloud.shape = [16, 3]
    cfg.task.shape_meta.cond.condition_pointcloud.shape = [16, 3]
    cfg.policy.down_dims = [32, 64, 128]
    cfg.policy.encoder_output_dim = 32
    cfg.policy.diffusion_step_embed_dim = 32
    cfg.policy.num_inference_steps = 2
    return cfg


@pytest.mark.parametrize('pc,depth', [(True, False), (False, True), (True, True)])
def test_backward_and_online_raw_vs_offline_converted(pc, depth):
    torch.set_num_threads(2)
    cfg = make_config(pc, depth)
    model = instantiate(cfg.policy)
    obs, cond, future = raw_inputs(horizon=cfg.horizon)
    if not pc:
        del obs['observation_pointcloud']
    if not depth:
        del obs['depth_image']
    o, c, f = relative_joint_inputs(obs, cond, future)
    actions = torch.randn(2, cfg.horizon, 29)
    norm = LinearNormalizer()
    norm.fit({**o, **c, 'action': actions}, last_n_dims=1)
    model.set_normalizer(norm)
    batch = dict(obs=o, cond=c, future_cond=f, action=actions)
    model.train()
    loss, _ = model.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with torch.no_grad():
        torch.manual_seed(123)
        online = model.predict_action(obs, cond, future)
        torch.manual_seed(123)
        offline = model.predict_action(o, c, f)
    torch.testing.assert_close(online['action_pred'], offline['action_pred'])
    assert online['action'].shape == (2, 1, 29)
    # Fresh checkpoint model must preserve the new encoder contract.
    restored = instantiate(cfg.policy)
    restored.load_state_dict(model.state_dict())
    assert restored.joints_relative_base


def test_one_switch_joints_and_pc_noise_without_mutation():
    model = instantiate(make_config().policy)
    model.aug_cfg.update(cond_aug_prob=1., augment_condition_pointcloud=False)
    obs, cond, future = relative_joint_inputs(*raw_inputs())
    batch = dict(obs=obs, cond=cond, future_cond=future)
    original = copy.deepcopy(batch)
    model.train()
    aug = model._augment_batch(batch)
    assert not torch.equal(aug['cond']['condition_pointcloud'], cond['condition_pointcloud'])
    assert not torch.equal(aug['cond']['motion_condition'][..., 9:], cond['motion_condition'][..., 9:])
    torch.testing.assert_close(aug['cond']['motion_condition'][..., :9], cond['motion_condition'][..., :9])
    dq = aug['cond']['motion_condition'][..., 9:] - cond['motion_condition'][..., 9:]
    df = aug['future_cond']['motion_condition'][..., 9:] - future['motion_condition'][..., 9:]
    torch.testing.assert_close(dq, dq[:, :1].expand_as(dq), atol=3e-7, rtol=0)
    torch.testing.assert_close(df, dq[:, :1].expand_as(df), atol=3e-7, rtol=0)
    for group in original:
        for key in original[group]:
            torch.testing.assert_close(batch[group][key], original[group][key])
    model.aug_cfg['augment_motion_condition'] = False
    off = model._augment_batch(batch)
    torch.testing.assert_close(off['cond']['condition_pointcloud'], cond['condition_pointcloud'])
    torch.testing.assert_close(off['cond']['motion_condition'], cond['motion_condition'])
    model.aug_cfg['augment_motion_condition'] = True
    model.eval()
    assert model._augment_batch(batch) is batch


def test_real_existing_dataset_without_reprocessing():
    path = os.environ.get('OHM_RELATIVE_TEST_DATA')
    if not path:
        pytest.skip('Set OHM_RELATIVE_TEST_DATA to an existing processed joint data.tar')
    ds = OHMDP3Dataset(path, horizon=8, n_obs_steps=2, n_prio_steps=6,
        future_cond_offsets=[10, 20], pad_before=1, pad_after=0,
        use_synthetic_robot_pointcloud=False, expected_with_base=True,
        expected_include_vel=True, expected_include_prev=True,
        expected_use_joints_condition=True, expected_relative_pose_to_base=True,
        expected_pc_frame='cam', val_ratio=0, max_episodes=1, joints_relative_base=True,
        cache_dir=os.environ.get('OHM_RELATIVE_TEST_CACHE'))
    assert ds.episodes[0]['proprio'].shape[-1] == 100
    assert ds.episodes[0]['motion_condition'].shape[-1] == 65
    for index in [0, min(10, len(ds)-1), len(ds)-1]:
        sample = ds[index]
        assert sample['obs']['proprio'].shape == (6, 93)
        assert sample['cond']['motion_condition'].shape == (8, 67)
        assert sample['future_cond']['motion_condition'].shape == (2, 67)
        torch.testing.assert_close(sample['cond']['motion_condition'][0, :3], torch.zeros(3))
    norm = ds.get_normalizer()
    assert norm['proprio'].params_dict['scale'].shape == (93,)
    assert norm['motion_condition'].params_dict['scale'].shape == (67,)
    torch.testing.assert_close(norm['motion_condition'].params_dict['scale'][:9], torch.ones(9))
    norm.normalize(ds[0]['cond'])


def test_dataset_window_conversion_uses_raw_storage():
    length, horizon = 14, 8
    obs, cond, _ = raw_inputs(batch=1, horizon=length, history=length)
    episode = {
        'proprio': obs['proprio'][0].numpy(),
        'motion_condition': cond['motion_condition'][0].numpy(),
        'actions': np.zeros((length, 29), np.float32),
        'observation_pointcloud': np.zeros((length, 16, 3), np.float32),
        'condition_pointcloud': cond['condition_pointcloud'][0].numpy(),
    }
    ds = OHMDP3Dataset.__new__(OHMDP3Dataset)
    ds.index, ds.episodes = [(0, 2)], [episode]
    ds.horizon, ds.n_obs_steps, ds.n_prio_steps = horizon, 2, 6
    ds.temporal_stride, ds.action_start_index = 1, 1
    ds.cover_valid_action_chunks = False
    ds.use_observation_pointcloud = True
    ds.use_synthetic_robot_pointcloud = ds.use_depth = False
    ds.future_cond_offsets = (10, 12)
    ds.joints_relative_base = True
    ds._action_clip = None
    sample = ds[0]
    assert sample['obs']['proprio'].shape == (6, 93)
    assert sample['cond']['motion_condition'].shape == (horizon, 67)
    torch.testing.assert_close(sample['cond']['motion_condition'][0, :3], torch.zeros(3))
    # Raw backing arrays remain the old transport representation and unchanged.
    assert episode['proprio'].shape[-1] == 100
    assert episode['motion_condition'].shape[-1] == 65
    np.testing.assert_array_equal(episode['motion_condition'], cond['motion_condition'][0].numpy())
    normalizer = ds.get_normalizer()
    assert normalizer['proprio'].params_dict['scale'].shape == (93,)
    assert normalizer['motion_condition'].params_dict['scale'].shape == (67,)
    torch.testing.assert_close(
        normalizer['motion_condition'].params_dict['scale'][:9], torch.ones(9)
    )
    normalizer.normalize(sample['cond'])
