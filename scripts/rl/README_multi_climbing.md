# Multi-motion climbing RL

在 31895 的 `/root/OHM` 下运行。此 launcher 复用
`run_train_variant_climbing.sh` 的训练、contact、viewer 和录像配置，切换到
`WholeBodyTrackingManagerMulti`。不会自动执行 retarget/convert/contact。

```bash
# Run from the repository root
# 只检查数据、场景、参数并打印命令，不启动 Isaac Sim / RL
bash scripts/rl/run_train_multi_climbing.sh --dry-run

# 训练默认三条，录像选择第二条 motion 对应的 env 1
bash scripts/rl/run_train_multi_climbing.sh \
  --gpu 0 --num-envs 4096 --max-iterations 100000 \
  --training-name climbing_shared_terrain \
  --headless True --video-enabled True --video-interval 200 \
  --video-width 1280 --video-height 720 --video-record-env-id 1 \
  --video-camera-offset 2.0,2.0,1.0 \
  --video-camera-target-offset 0.0,0.0,0.3

# 自定义有序 motion 列表；可以传完整路径或相对于 motion-dir 的文件名
bash scripts/rl/run_train_multi_climbing.sh \
  --motion-dir data/retargeting/converted_res/climbing/hf_short15_retarget \
  --motion-files hf_climb_15_mj.npz hf_climb_16_mj.npz hf_climb_18_mj.npz \
  --num-envs 12 --dry-run
```

也可直接编辑 shell 中的 `DEFAULT_MOTION_FILES`，或使用 `MOTION_FILES` 环境变量
（逗号分隔）。CLI 参数优先于环境变量。`--help` 展示完整参数。

## 数据与地形

已验证的同地形 motion 组合是 `hf_short15_retarget` 下的 hf_climb_15/16/18，分别为
309/284/280 steps，50 Hz。每个环境固定分配一条 motion：
`motion_id = env_id % motion_count`，各 motion 的环境数量尽可能均匀。

默认从 converted_res 路径推导对应 contact_res；也可通过
`--contact-files PATH PATH ...` 或 CSV 环境变量 `CONTACT_FILES` 指定，数量、顺序
必须与 motion 一致。默认启用 contact，检查 contact 的帧数及形状。

从 contact 旁的 `.pipeline.json` 读取保存的缩放地形，也支持
`--terrain-urdf PATH` / `OBJECT_URDF_FILE` 显式指定。关闭 contact 时仍需要这些
pipeline 元数据来验证每条 motion 的场景。不会重新拟合或缩放地形。

**当前 simulator 每次训练只加载一种 terrain URDF。** 因此同批 motion 必须对应
相同的碰撞几何、位置和尺寸；预检比较实际 mesh，而非只比较文件名。
不同场景的 15 条或 50 条轨迹不能直接全部混在一起训练。15/16/18 三条共享同一地形；用户修改默认列表后仍需满足同地形约束。
支持 `--randomization-mode none|robot_init`，默认 robot_init；障碍 box 缩放默认开启（0.95～1.05），地面平板排除；trajectory augmentation 默认开启，参数与原多轨迹脚本一致。

## Viewer 与视频 camera

两套 camera 分开配置：

- GUI viewer：`--headless False` 开启；`--camera-pos 2.5,-2.5,1.6`、
  `--camera-target 0,0,0.8`、`--viewer-enable-tracking True`。
  环境变量为 `VIEWER_CAMERA_POS`、`VIEWER_CAMERA_TARGET`、`VIEWER_ENABLE_TRACKING`。
- 视频：默认开启、1280×720、interval=200，沿用原 recorder 的 episode 调度。
  `--video-camera-offset` 和 `--video-camera-target-offset` 是相对跟随机器人的偏移，
  `--video-camera-smoothing 0.95` 控制平滑。对应环境变量为
  `VIDEO_CAMERA_OFFSET`、`VIDEO_CAMERA_TARGET_OFFSET`、`VIDEO_CAMERA_SMOOTHING`。
- `--video-record-env-id` / `VIDEO_RECORD_ENV_ID` 默认 0，选择录制的环境；默认列表下
  0/1/2 分别对应 hf_climb_15/16/18。一次录一个环境，不会自动轮流录所有 motion。
- `--video-upload-to-wandb True|False` 默认 True，沿用单条脚本。

## 常用参数

| CLI | 环境变量 | 默认 |
| --- | --- | --- |
| `--num-envs` | `TRAINING_NUM_ENVS` | 4096 |
| `--max-iterations` | `TRAINING_ITERATIONS` | 1000000 |
| `--seed` | `TRAINING_SEED` | 1 |
| `--training-name` | `TRAINING_NAME` | g1_29dof_wbt_climbing_multi |
| `--checkpoint` | `TRAINING_CHECKPOINT` | 空 |
| `--gpu` | `CUDA_VISIBLE_DEVICES` | 0 |
| `--headless` | `TRAINING_HEADLESS` | True |
| `--env-spacing` | `ISAAC_ENV_SPACING` | 5.0 |
| `--contact-enabled` | `CONTACT_ENABLED` | True |
| `--randomization-mode` | `RANDOMIZATION_MODE` | robot_init |
| `--logger` | `LOGGER_PRESET` | wandb |
| `--init-at-random-ep-len` | `INIT_AT_RANDOM_EP_LEN` | False |
| `--video-enabled` | `VIDEO_ENABLED` | True |
| `--video-interval` | `VIDEO_INTERVAL` | 200 |
| `--video-width` / `--video-height` | `VIDEO_WIDTH` / `VIDEO_HEIGHT` | 1280 / 720 |

初始化扰动幅度通过 shell 中的 `ROBOT_POSITION_NOISE`、
`ROBOT_POSITION_NOISE_LIMIT`、`ROBOT_ROTATION_NOISE`、
`ROBOT_ROTATION_NOISE_LIMIT` 调整。其他 train_agent 参数可放在 `--` 后传入；
场景和 motion 等核心参数应使用上述专用选项，以确保预检有效。

预检使用 `PREFLIGHT_PYTHON`（默认 hsretargeting Python），实际训练通过原单条脚本
激活 hssim。已验证 launcher → 单条脚本 → Tyro 的完整参数解析，包括 camera、
video、contact 与 multi-motion 环境；这不等同于实际 Isaac Sim 渲染或 RL rollout 验证。

## Trajectory augmentation（默认开启）

所有参数、CLI 处理和 NPZ/URDF 预检均在 `run_train_multi_climbing.sh` 内，
不再依赖独立 Python helper。Python 预检内嵌于 shell；训练复用单条 climbing launcher。

- `RANDOMIZE_TRAJECTORY=True` / `--randomize-trajectory True`。
- `VALIDATE_TRAJECTORY=True` / `--validate-trajectory True`：现有完整轨迹 IK 验证。
- Global：yaw ±0.05 rad，translation ±[0.02,0.02,0] m。
- Interaction/wrists：yaw ±0.1 rad，translation ±[0.04,0.04,0] m。
- Root、ankle：各 yaw ±0.015 rad，translation ±[0.005,0.005,0] m。
- `TRAJECTORY_ORIGINAL_REFERENCE_FRACTION=0.05`：每个模板保留原始参考的数量向上取整。
- 其他 `TRAJECTORY_*` 参数均列在 shell 顶部，有对应的小写短横线 CLI，
  例如 `--trajectory-global-translation-range '[0.02,0.02,0]'`。

轨迹扰动与障碍缩放分别采样；IK 验证运动学可达性，不验证 terrain
碰撞/支撑接触。Contact 标签沿用输入，terrain-contact 一致性仍需后续评估。
`--randomize-trajectory False` 可关闭；`--randomization-mode none` 只关闭初始化扰动。

重复 motion 条目保留为独立模板，影响分配权重和原始参考配额的取整。
通常每条 motion 列一次即可，每个环境都会独立采样 augmentation。

## 障碍尺寸 randomization

- `RANDOMIZE_OBJECT_SCALE=True` / `--randomize-object-scale True`，默认开启。
- `OBJECT_SCALE_RANGE='[0.95,1.05]'` / `--object-scale-range '[0.95,1.05]'`。
  每个环境、每个非地面 link 的 X/Y/Z 独立均匀采样，启动时一次，reset 不重新采样。
  比例乘在已保存的 retarget 地形尺寸上，不会修改原 URDF/OBJ。
- `TERRAIN_SCALE_EXCLUDED_LINKS=auto` / `--terrain-scale-excluded-links auto`：
  识别 XY 均至少 2m、厚度不超过 0.15m、顶面高度不超过 0.15m 的大平板并排除。
  也可显式指定 URDF link 名 CSV；`none` 表示无排除。启动输出实际排除列表。
  对 15/16/18 排除 `multi_boxes_box2_link`，保留 3.708m 大底板。
- 缩放以障碍 mesh 的局部包围盒底面中心为锚点，不改变底面中心位置。
  碰撞与外观使用相同缩放；自动设置 `replicate_physics=False` 支持不同环境几何。
- 日志中的 `Object scale geometry audit` 指向本次采样 JSON，记录每个 link 的
  XYZ factors 和缩放前后 bounds，包括被排除平板的恒等比例。
- 参考轨迹和 contact 标签不会随 box 尺寸重新 retarget；这是轻微场景扰动训练，
  不保证原接触点仍精确落在缩放后的表面。
