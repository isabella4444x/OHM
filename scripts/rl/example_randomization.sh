python -m ohm.rl.train_agent \
  exp:g1-29dof-wbt-w-object \
  logger:wandb \
  algo:ppo \
  --command.setup-terms.motion-command.params.motion-config.motion-file data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz \
  --training.num-envs 4096 \
  --training.headless True \
  --training.name g1_wbt_object_w_noise \
  --randomization.setup-terms.randomize-object-rigid-body-mass-startup.params.mass-distribution-params "[0.0,2.0]" \
  --randomization.setup-terms.randomize-object-rigid-body-material-startup.params.static-friction-range "[0.05,1.2]" \
  --randomization.setup-terms.randomize-object-rigid-body-material-startup.params.dynamic-friction-range "[0.05,1.0]" \
  --randomization.setup-terms.randomize-object-rigid-body-material-startup.params.restitution-range "[0.0,0.3]" \
  --randomization.setup-terms.randomize-object-rigid-body-inertia-startup.params.inertia-distribution-params-dict.Ixx "[0.5,1.5]" \
  --randomization.setup-terms.randomize-object-rigid-body-inertia-startup.params.inertia-distribution-params-dict.Iyy "[0.8,1.2]" \
  --randomization.setup-terms.randomize-object-rigid-body-inertia-startup.params.inertia-distribution-params-dict.Izz "[0.8,1.2]" \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 1.0 \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.root-pos "[0.05,0.05,0.01]" \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.root-rot "[0.10,0.10,0.20]" \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.object-pos "[0.08,0.08,0.02]" \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.object-rot "[0.05,0.05,0.20]"