import copy
import torch
import hydra
from ohm.distill.dagger.policy import compose_student_config
from ohm.distill.dp3.model.common.normalizer import SingleFieldLinearNormalizer

torch.set_num_threads(2)
cfg = compose_student_config('train_ohm_dp3_mlp')
model = hydra.utils.instantiate(cfg.policy)
assert not any('ConditionalUnet' in type(m).__name__ for m in model.modules())
for key in ('proprio', 'observation_pointcloud', 'synthetic_robot_pointcloud',
            'depth_image', 'motion_condition', 'condition_pointcloud', 'action'):
    model.normalizer[key] = SingleFieldLinearNormalizer.create_identity()
for prio_steps, use_pc, use_depth, mask_vis in ((2, True, False, True), (6, True, False, True), (2, False, True, True), (2, True, True, False)):
    cfg.policy.n_prio_steps = prio_steps
    cfg.policy.use_observation_pointcloud = use_pc
    cfg.policy.use_depth = use_depth
    cfg.policy.mask_vis_cond = mask_vis
    model = hydra.utils.instantiate(cfg.policy)
    for key in ('proprio', 'observation_pointcloud', 'synthetic_robot_pointcloud',
                'depth_image', 'motion_condition', 'condition_pointcloud', 'action'):
        model.normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    def group(meta, length):
        return {key: torch.randn(2, prio_steps if key == 'proprio' else length, *list(value.shape))
                for key, value in meta.items()}
    batch = dict(obs=group(cfg.policy.shape_meta.obs, 2),
                 cond=group(cfg.policy.shape_meta.cond, 8),
                 future_cond=group(cfg.policy.shape_meta.cond, 2),
                 action=torch.randn(2, 8, 29), action_loss_mask=torch.ones(2, 8, 29))
    model._return_bc_loss_per_sample = True
    loss, info = model(batch)
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    result = model.predict_action(batch['obs'], batch['cond'], batch['future_cond'])
    assert result['action'].shape == (2, 1, 29)
    assert torch.equal(result['action'], model.predict_action(batch['obs'], batch['cond'], batch['future_cond'])['action'])
    assert torch.equal(model.action_target(batch['action']), batch['action'][:, 1:2])
    changed = copy.deepcopy(batch)
    changed['action'][:, 2:] += 100
    model.aug_cfg = {}
    assert torch.allclose(model.compute_loss(batch)[0], model.compute_loss(changed)[0])
    restored = hydra.utils.instantiate(cfg.policy)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    assert torch.allclose(result['action'], restored.predict_action(batch['obs'], batch['cond'], batch['future_cond'])['action'])
    print('PASS prio_steps', prio_steps, 'pc/depth/mask', use_pc, use_depth, mask_vis, 'loss', loss.item(), 'shape', result['action'].shape)
