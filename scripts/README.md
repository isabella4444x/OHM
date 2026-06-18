# Scripts

Each subdirectory contains runnable shell scripts for concrete workflows. The
scripts call implementation modules under `ohm/` directly.

```bash
bash scripts/retarget/run_omomo_retarget.sh
bash scripts/rl/run_train.sh
bash scripts/rl/run_eval.sh
bash scripts/distill/run_distill_train.sh
bash scripts/play/run_play.sh
```

## Workflow Boundaries

- `rl/run_train.sh`: train a `.pt` RL expert in the training simulator.
- `rl/run_eval.sh`: evaluate a `.pt` checkpoint in the training simulator and report metrics.
- `play/run_play.sh`: run an exported `.onnx` policy through the deployment/inference runtime.
- `collect/run_collect.sh`: roll out an expert and write an offline dataset.

## Offline Collection

`collect/run_collect.sh` restores and plays a trained simulator expert
through `ohm.collect.play_collect_data`, writing rich trajectories into one `data.tar`. Run
`collect/run_inspect_distill_data.sh` to inspect the available raw channels.
After explicitly selecting a student data contract, run
`collect/run_process_distill_data.sh` to build model-ready
`(observation, condition, action)` episodes. Use
`collect/run_visualize_distill_data.sh` to plot a rollout.
