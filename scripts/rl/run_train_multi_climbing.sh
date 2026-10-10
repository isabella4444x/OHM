#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
cd "$SCRIPT_DIR/../.."

# Edit this ordered list, or replace it with --motion-files PATH [PATH ...].
# All entries must share terrain geometry. Known compatible group:
# hf_climb_15 / hf_climb_16 / hf_climb_18 (309 / 284 / 280 steps).
#   data/retargeting/converted_res/climbing/hf_short15_retarget/hf_climb_25_mj.npz
#   data/retargeting/converted_res/climbing/hf_short15_retarget/hf_climb_26_mj.npz
#   data/retargeting/converted_res/climbing/hf_short15_retarget/hf_climb_27_mj.npz
  
DEFAULT_MOTION_FILES=(
    data/retargeting/converted_res/climbing/mocap_climb_seq_0_mj.npz
    # data/retargeting/converted_res/climbing/hf_robot_terrain/climb_02_z_scale_1.0_mj.npz
)
# Optional environment CSV list, like run_train_multi_trajs_randomization.sh.
export MOTION_FILES="${MOTION_FILES:-$(IFS=,; echo "${DEFAULT_MOTION_FILES[*]}")}"
export MOTION_DIR="${MOTION_DIR:-data/retargeting/converted_res/climbing}"
export CONTACT_FILES="${CONTACT_FILES:-}" # Ordered CSV; empty => infer contact_res paths.
export CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
export OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-}" # Empty => infer saved, scaled terrain from pipeline JSON.

export TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-1024}"
export TRAINING_HEADLESS="${TRAINING_HEADLESS:-True}"
export TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_climb_seq_0}"
export TRAINING_SEED="${TRAINING_SEED:-1}"
export TRAINING_ITERATIONS="${TRAINING_ITERATIONS:-1000000}"
# Resume training: paste the saved model_XXXXX.pt path here; empty starts a new run.
# CLI --resume-ckpt PATH (alias: --checkpoint PATH) overrides this setting.
export RESUME_CKPT="${RESUME_CKPT:-}"
export TRAINING_CHECKPOINT="${RESUME_CKPT:-${TRAINING_CHECKPOINT:-}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-5.0}"
export LOGGER_PRESET="${LOGGER_PRESET:-wandb}"
export INIT_AT_RANDOM_EP_LEN="${INIT_AT_RANDOM_EP_LEN:-False}"

# Obstacle geometry, robot-init noise, and trajectory augmentation are independent.
# IK validation does not validate terrain contacts. Scale factors are relative to
# the saved retarget terrain, sampled once per body/environment at startup.
export RANDOMIZE_OBJECT_SCALE="${RANDOMIZE_OBJECT_SCALE:-True}"
export OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-[0.95,1.05]}"
# auto: exclude low thin slabs >=2m in X/Y, <=0.15m thick, top <=0.15m.
# Or provide an explicit CSV of terrain URDF link names (none disables exclusion).
export TERRAIN_SCALE_EXCLUDED_LINKS="${TERRAIN_SCALE_EXCLUDED_LINKS:-auto}"
export RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-robot_init}" # none | robot_init
export ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
export ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
export ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
export ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

# Same trajectory augmentation defaults as run_train_multi_trajs_randomization.sh.
export RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
export TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
export TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
export TRAJECTORY_ROTATION_RANGE="${TRAJECTORY_ROTATION_RANGE:-0.1}"
export TRAJECTORY_TRANSLATION_RANGE="${TRAJECTORY_TRANSLATION_RANGE:-[0.04,0.04,0.0]}"
export TRAJECTORY_ROOT_ROTATION_RANGE="${TRAJECTORY_ROOT_ROTATION_RANGE:-0.015}"
export TRAJECTORY_ROOT_TRANSLATION_RANGE="${TRAJECTORY_ROOT_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
export TRAJECTORY_ANKLE_ROTATION_RANGE="${TRAJECTORY_ANKLE_ROTATION_RANGE:-0.015}"
export TRAJECTORY_ANKLE_TRANSLATION_RANGE="${TRAJECTORY_ANKLE_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
export VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-True}"
export TRAJECTORY_VALIDATION_THRESHOLD="${TRAJECTORY_VALIDATION_THRESHOLD:-0.08}"
export TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD:-0.05}"
export TRAJECTORY_MAX_VALIDATION_ATTEMPTS="${TRAJECTORY_MAX_VALIDATION_ATTEMPTS:-3}"
export TRAJECTORY_VALIDATION_IK_ITERATIONS="${TRAJECTORY_VALIDATION_IK_ITERATIONS:-8}"
export TRAJECTORY_VALIDATION_IK_DAMPING="${TRAJECTORY_VALIDATION_IK_DAMPING:-0.05}"
export TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD:-0.2}"
export TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD:-0.15}"
export TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT="${TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT:-0.25}"
export TRAJECTORY_VALIDATION_POSTURE_GAIN="${TRAJECTORY_VALIDATION_POSTURE_GAIN:-0.1}"
export TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

export VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
export VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
export VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
export VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
export VIDEO_INTERVAL="${VIDEO_INTERVAL:-200}"
export VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
export VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
# Video camera is separate from the GUI viewer camera: offsets track the robot.
# record_env_id % number_of_motions selects the motion shown in the recording.
export VIDEO_RECORD_ENV_ID="${VIDEO_RECORD_ENV_ID:-0}"
export VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.0,2.0,1.0}"
export VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0.0,0.0,0.3}"
export VIDEO_CAMERA_SMOOTHING="${VIDEO_CAMERA_SMOOTHING:-0.95}"
export VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-True}"

# Preflight needs numpy/trimesh, but never starts Isaac Sim. The existing variant
# launcher activates hssim for the actual training command after checks pass.
PREFLIGHT_PYTHON="${PREFLIGHT_PYTHON:-${CONDA_PREFIX:-$HOME/miniconda3/envs/hssim}/bin/python}"
# Keep NPZ/URDF preflight and CLI handling here; no external Python helper.
export CLIMBING_PROJECT_ROOT="$PWD"
exec "$PREFLIGHT_PYTHON" - "$@" <<'PYTHON'

"""Validate a shared-terrain motion group and invoke the existing climbing trainer."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ["CLIMBING_PROJECT_ROOT"])


def boolean(value):
    if str(value).lower() in ('true', '1'): return 'True'
    if str(value).lower() in ('false', '0'): return 'False'
    raise argparse.ArgumentTypeError('expected True/False or 1/0')


def positive(value):
    value = int(value)
    if value < 1: raise argparse.ArgumentTypeError('must be positive')
    return value


def split_csv(value):
    if not value: return []
    values = [v.strip() for v in value.split(',')]
    if not all(values): raise ValueError('File list contains an empty entry')
    return values


def pose(origin):
    matrix = np.eye(4)
    if origin is not None:
        matrix[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return matrix


def terrain_geometry(path):
    """Compare actual world collision meshes, including fixed joints and scales."""
    root = ET.parse(path).getroot()
    edges = {}
    for joint in root.findall('joint'):
        if joint.get('type') != 'fixed': raise ValueError(f'Terrain must be static: {path}')
        edges[joint.find('child').get('link')] = (joint.find('parent').get('link'), pose(joint.find('origin')))
    def world(name, seen=()):
        if name in seen: raise ValueError(f'Cyclic URDF: {path}')
        if name not in edges: return np.eye(4)
        parent, local = edges[name]
        return world(parent, (*seen, name)) @ local
    geometry = []
    for link in root.findall('link'):
        for collision in link.findall('collision'):
            mesh = collision.find('geometry/mesh')
            if mesh is None: raise ValueError(f'Expected mesh terrain collision: {path}')
            file = (path.parent / mesh.get('filename')).resolve()
            if not file.is_file(): raise FileNotFoundError(file)
            loaded = trimesh.load(file, force='mesh', process=False)
            loaded.vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            loaded.apply_transform(world(link.get('name')) @ pose(collision.find('origin')))
            # Triangle soup retains collision topology; ignores vertex/face order and names.
            triangles = []
            for triangle in loaded.triangles:
                triangles.append(tuple(sorted(tuple(v) for v in np.round(triangle, 6))))
            geometry.append(tuple(sorted(triangles)))
    if not geometry: raise ValueError(f'No terrain collision meshes: {path}')
    return tuple(sorted(geometry))


def saved_terrain(contact):
    def localize(value):
        path = Path(value)
        legacy = Path("/root/OHM")
        if path.is_absolute() and (str(path) == str(legacy) or str(path).startswith(str(legacy) + "/")):
            path = ROOT / str(path)[len(str(legacy)) + 1:]
        elif not path.is_absolute():
            path = ROOT / path
        return path.resolve()
    candidates = [contact.with_suffix(".pipeline.json"), contact.with_name(contact.stem.removesuffix("_mj") + ".pipeline.json")]
    for candidate in candidates:
        if not candidate.is_file(): continue
        record = json.loads(candidate.read_text())
        if record.get("urdf"):
            urdf = localize(record["urdf"])
            if urdf.is_file(): return urdf
        if record.get("assets") and record.get("terrain_scale"):
            tag = "_".join(f"{x:.2f}" for x in record["terrain_scale"])
            urdf = localize(record["assets"]) / f"multi_boxes_scaled_{tag}.urdf"
            if urdf.is_file(): return urdf
    raise ValueError(f"No usable terrain provenance for {contact}; expected paired pipeline JSON")


def main(argv=None):
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__, epilog='Extra train_agent options: put them after --. One shared terrain per run; mismatched terrain groups are rejected.')
    p.add_argument('--motion-files', '--file-list', nargs='+', help='Ordered paths; overrides MOTION_FILES CSV / script defaults')
    p.add_argument('--motion-dir', default=os.getenv('MOTION_DIR', 'data/retargeting/converted_res/climbing'))
    p.add_argument('--contact-files', nargs='+', help='Ordered contact paths; otherwise inferred')
    p.add_argument('--terrain-urdf', '--object-urdf-file', default=os.getenv('OBJECT_URDF_FILE') or None)
    fields = [
        ('randomize-object-scale', 'RANDOMIZE_OBJECT_SCALE', 'True', boolean),
        ('object-scale-range', 'OBJECT_SCALE_RANGE', '[0.95,1.05]', str),
        ('terrain-scale-excluded-links', 'TERRAIN_SCALE_EXCLUDED_LINKS', 'auto', str),
        ('contact-enabled', 'CONTACT_ENABLED', 'True', boolean),
        ('num-envs', 'TRAINING_NUM_ENVS', '4096', positive),
        ('headless', 'TRAINING_HEADLESS', 'True', boolean),
        ('training-name', 'TRAINING_NAME', 'g1_29dof_wbt_climbing_multi', str),
        ('seed', 'TRAINING_SEED', '1', int),
        ('max-iterations', 'TRAINING_ITERATIONS', '1000000', positive),
        ('checkpoint', 'TRAINING_CHECKPOINT', '', str),
        ('gpu', 'CUDA_VISIBLE_DEVICES', '0', str),
        ('env-spacing', 'ISAAC_ENV_SPACING', '5.0', float),
        ('logger', 'LOGGER_PRESET', 'wandb', str),
        ('video-enabled', 'VIDEO_ENABLED', 'True', boolean),
        ('video-interval', 'VIDEO_INTERVAL', '200', positive),
        ('video-width', 'VIDEO_WIDTH', '1280', positive),
        ('video-height', 'VIDEO_HEIGHT', '720', positive),
        ('video-upload-to-wandb', 'VIDEO_UPLOAD_TO_WANDB', 'True', boolean),
        ('viewer-enable-tracking', 'VIEWER_ENABLE_TRACKING', 'True', boolean),
        ('camera-pos', 'VIEWER_CAMERA_POS', '2.5,-2.5,1.6', str),
        ('camera-target', 'VIEWER_CAMERA_TARGET', '0.0,0.0,0.8', str),
        ('init-at-random-ep-len', 'INIT_AT_RANDOM_EP_LEN', 'False', boolean),
        ('video-record-env-id', 'VIDEO_RECORD_ENV_ID', '0', int),
        ('video-camera-offset', 'VIDEO_CAMERA_OFFSET', '2.0,2.0,1.0', str),
        ('video-camera-target-offset', 'VIDEO_CAMERA_TARGET_OFFSET', '0.0,0.0,0.3', str),
        ('video-camera-smoothing', 'VIDEO_CAMERA_SMOOTHING', '0.95', float),
        ('randomize-trajectory', 'RANDOMIZE_TRAJECTORY', 'True', boolean),
        ('trajectory-global-rotation-range', 'TRAJECTORY_GLOBAL_ROTATION_RANGE', '0.05', float),
        ('trajectory-global-translation-range', 'TRAJECTORY_GLOBAL_TRANSLATION_RANGE', '[0.02,0.02,0.0]', str),
        ('trajectory-rotation-range', 'TRAJECTORY_ROTATION_RANGE', '0.1', float),
        ('trajectory-translation-range', 'TRAJECTORY_TRANSLATION_RANGE', '[0.04,0.04,0.0]', str),
        ('trajectory-root-rotation-range', 'TRAJECTORY_ROOT_ROTATION_RANGE', '0.015', float),
        ('trajectory-root-translation-range', 'TRAJECTORY_ROOT_TRANSLATION_RANGE', '[0.005,0.005,0.0]', str),
        ('trajectory-ankle-rotation-range', 'TRAJECTORY_ANKLE_ROTATION_RANGE', '0.015', float),
        ('trajectory-ankle-translation-range', 'TRAJECTORY_ANKLE_TRANSLATION_RANGE', '[0.005,0.005,0.0]', str),
        ('validate-trajectory', 'VALIDATE_TRAJECTORY', 'True', boolean),
        ('trajectory-validation-threshold', 'TRAJECTORY_VALIDATION_THRESHOLD', '0.08', float),
        ('trajectory-validation-projection-threshold', 'TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD', '0.05', float),
        ('trajectory-max-validation-attempts', 'TRAJECTORY_MAX_VALIDATION_ATTEMPTS', '3', positive),
        ('trajectory-validation-ik-iterations', 'TRAJECTORY_VALIDATION_IK_ITERATIONS', '8', positive),
        ('trajectory-validation-ik-damping', 'TRAJECTORY_VALIDATION_IK_DAMPING', '0.05', float),
        ('trajectory-validation-orientation-threshold', 'TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD', '0.2', float),
        ('trajectory-validation-projection-orientation-threshold', 'TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD', '0.15', float),
        ('trajectory-validation-orientation-weight', 'TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT', '0.25', float),
        ('trajectory-validation-posture-gain', 'TRAJECTORY_VALIDATION_POSTURE_GAIN', '0.1', float),
        ('trajectory-original-reference-fraction', 'TRAJECTORY_ORIGINAL_REFERENCE_FRACTION', '0.05', float),
    ]
    for flag, env, default, kind in fields:
        aliases = ['--resume-ckpt', '--resume_ckpt'] if flag == 'checkpoint' else []
        p.add_argument('--'+flag, *aliases, default=os.getenv(env, default), type=kind)
    p.add_argument('--randomization-mode', choices=['none','robot_init'], default=os.getenv('RANDOMIZATION_MODE','robot_init'))
    p.add_argument('--dry-run', action='store_true', help='Validate data and print invocation; do not activate simulator or train')
    p.add_argument('extra', nargs=argparse.REMAINDER, help='Additional train_agent overrides after --')
    args = p.parse_args(argv)
    for value in (args.camera_pos, args.camera_target, args.video_camera_offset, args.video_camera_target_offset):
        try:
            xyz = [float(x) for x in value.split(',')]
        except ValueError:
            p.error('Camera position/target/offset must be comma-separated numeric x,y,z')
        if len(xyz) != 3 or not np.isfinite(xyz).all():
            p.error('Camera position/target/offset require three finite coordinates')
    for flag, name, _, kind in fields:
        if not name.startswith('TRAJECTORY_'): continue
        value = getattr(args, flag.replace('-', '_'))
        if kind is str:
            try: values = json.loads(value)
            except (ValueError, TypeError): p.error(flag + ' must be a JSON list [x,y,z]')
            if not isinstance(values, list) or len(values) != 3 or not all(isinstance(x, (int,float)) and np.isfinite(x) and x >= 0 for x in values):
                p.error(flag + ' requires three finite non-negative values')
        elif not np.isfinite(value) or value < 0:
            p.error(flag + ' must be finite and non-negative')
    if args.trajectory_original_reference_fraction > 1:
        p.error('trajectory-original-reference-fraction must be in [0,1]')
    names = args.motion_files if args.motion_files is not None else split_csv(os.getenv('MOTION_FILES',''))
    if len(names) < 1: p.error('Provide at least one motion file')
    if args.num_envs < len(names): p.error('num-envs must be >= number of motions')
    if not 0 <= args.video_record_env_id < args.num_envs: p.error('video-record-env-id must be in [0,num-envs)')
    if not 0 <= args.video_camera_smoothing < 1: p.error('video-camera-smoothing must be in [0,1)')
    if args.env_spacing <= 0: p.error('env-spacing must be positive')
    if args.randomization_mode not in ('none','robot_init'): p.error('randomization-mode must be none or robot_init; terrain and references must remain paired')
    def resolve_motion(name):
        options = [Path(name), Path(args.motion_dir)/name, ROOT/'data/retargeting/converted_res'/name]
        result = next((x.resolve() for x in options if x.is_file()), None)
        if result is None: raise FileNotFoundError(f'Missing motion: {name}')
        return result
    motions = [resolve_motion(n) for n in names]
    # Preserve repeated entries as explicit per-template sampling weights.
    contacts = args.contact_files if args.contact_files is not None else split_csv(os.getenv('CONTACT_FILES',''))
    if contacts:
        contacts = [Path(x).resolve() for x in contacts]
    else:
        contacts = []
        for motion in motions:
            # resolve() follows the shared-storage symlinks on this host.
            marker = '/converted_res/'
            if marker not in str(motion): raise ValueError(f'Cannot infer contact for {motion}; supply --contact-files')
            contacts.append(Path(str(motion).replace(marker,'/contact_res/',1)))
    if len(contacts) != len(motions): p.error('CONTACT_FILES and MOTION_FILES must have equal lengths')
    terrains = [saved_terrain(c) for c in contacts]
    terrain = Path(args.terrain_urdf).resolve() if args.terrain_urdf else terrains[0]
    signature = terrain_geometry(terrain)
    try: scale_range = json.loads(args.object_scale_range)
    except ValueError: p.error('object-scale-range must be [min,max]')
    if not isinstance(scale_range, list) or len(scale_range) != 2 or not all(isinstance(x,(int,float)) and np.isfinite(x) and x>0 for x in scale_range) or scale_range[0]>scale_range[1]:
        p.error('object-scale-range requires two finite positive ordered factors')
    terrain_root = ET.parse(terrain).getroot()
    links = {link.get('name'): link for link in terrain_root.findall('link') if link.findall('collision')}
    terrain_edges = {joint.find('child').get('link'):
                     (joint.find('parent').get('link'), pose(joint.find('origin')))
                     for joint in terrain_root.findall('joint')}
    def terrain_world(name):
        if name not in terrain_edges: return np.eye(4)
        parent, local = terrain_edges[name]
        return terrain_world(parent) @ local
    if args.terrain_scale_excluded_links == 'auto':
        excluded_links = []
        for name, link in links.items():
            vertices = []
            for collision in link.findall('collision'):
                mesh = collision.find('geometry/mesh')
                loaded = trimesh.load(terrain.parent/mesh.get('filename'), force='mesh', process=False)
                loaded.vertices *= np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                loaded.apply_transform(terrain_world(name) @ pose(collision.find('origin')))
                vertices.append(loaded.vertices)
            vertices = np.concatenate(vertices)
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            size = hi-lo
            if min(size[:2]) >= 2.0 and size[2] <= 0.15 and hi[2] <= 0.15:
                excluded_links.append(name)
    else:
        excluded_links = [] if args.terrain_scale_excluded_links == 'none' else split_csv(args.terrain_scale_excluded_links)
        if set(excluded_links)-set(links): p.error('Unknown terrain exclusion link name')

    lengths = []
    body_names = None
    for motion, contact, own_terrain in zip(motions, contacts, terrains):
        if terrain_geometry(own_terrain) != signature:
            raise ValueError(f'Terrain mismatch for {motion.name}: {own_terrain}. Current simulator has one terrain URDF per run; select motions from the same terrain/scale group.')
        with np.load(motion,allow_pickle=False) as data:
            n = len(data['joint_pos'])
            if n < 2 or data['joint_pos'].shape[1] != 36 or not np.isfinite(data['joint_pos']).all(): raise ValueError(f'Invalid motion: {motion}')
            if float(np.asarray(data['fps']).item()) != 50: raise ValueError(f'Expected 50 Hz: {motion}')
            if 'object_pos_w' in data: raise ValueError(f'Dynamic object motion supplied as climbing: {motion}')
            names = data['body_names'].tolist()
            if body_names is not None and names != body_names: raise ValueError('Motion body ordering differs; reconvert with a consistent scene layout')
            body_names = names
            lengths.append(n)
        if args.contact_enabled == 'True':
            with np.load(contact,allow_pickle=False) as data:
                if data['contact'].shape != (n,15,2): raise ValueError(f'Contact shape mismatch: {contact}')
    if args.checkpoint:
        args.checkpoint = str(Path(args.checkpoint).expanduser().resolve())
        if not Path(args.checkpoint).is_file(): raise FileNotFoundError(args.checkpoint)
    env = os.environ.copy()
    for flag, name, _, _ in fields: env[name] = str(getattr(args,flag.replace('-','_')))
    env.update(MOTION_FILE=str(motions[0]), CONTACT_FILE=str(contacts[0]) if args.contact_enabled=='True' else '',
               OBJECT_URDF_FILE=str(terrain), RANDOMIZATION_MODE=args.randomization_mode)
    extra = args.extra[1:] if args.extra[:1] == ['--'] else args.extra
    protected = ('--env-class','--robot.object.', '--command.setup-terms.motion-command.params.motion-config.motion-',
                 '--command.setup-terms.motion-command.params.motion-config.contact-',
                 '--simulator.config.randomize-object-scale', '--command.setup-terms.motion-command.params.motion-config.randomize-trajectory')
    if any(a.replace('_','-').startswith(protected) for a in extra):
        p.error('Use the named script options for environment, motion/contact and terrain settings')
    cmd = ['bash', str(ROOT/'scripts/rl/run_train_variant_climbing.sh'),
           '--env-class','ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti',
           '--command.setup-terms.motion-command.params.motion-config.motion-files',repr([str(x) for x in motions]),
           '--command.setup-terms.motion-command.params.motion-config.contact-files',repr([str(x) for x in contacts] if args.contact_enabled=='True' else []),

           '--simulator.config.randomize-object-scale', args.randomize_object_scale,
           '--simulator.config.object-scale-range.x', repr(tuple(scale_range)),
           '--simulator.config.object-scale-range.y', repr(tuple(scale_range)),
           '--simulator.config.object-scale-range.z', repr(tuple(scale_range)),
           '--simulator.config.object-scale-excluded-links', repr(excluded_links),
           '--simulator.config.terrain-scale-anchor-bottom', 'True',
           '--training.seed',str(args.seed),'--algo.config.num-learning-iterations',str(args.max_iterations),
           'logger.video.camera:cartesian-camera-config',
           '--logger.video.camera.offset','['+args.video_camera_offset+']',
           '--logger.video.camera.target-offset','['+args.video_camera_target_offset+']',
           '--logger.video.camera.smoothing',str(args.video_camera_smoothing),
           '--logger.video.record-env-id',str(args.video_record_env_id)]
    if args.randomize_object_scale == 'True':
        cmd += ['--simulator.config.scene.replicate-physics','False']
    for flag, name, _, _ in fields:
        if name.startswith('TRAJECTORY_') or name in ('RANDOMIZE_TRAJECTORY','VALIDATE_TRAJECTORY'):
            cmd += ['--command.setup-terms.motion-command.params.motion-config.'+flag, str(getattr(args, flag.replace('-','_')))]
    if args.checkpoint:
        cmd += ['--training.checkpoint', args.checkpoint, '--algo.config.load-optimizer', 'True']
        print(f'Resume checkpoint: {args.checkpoint} (policy, critic, optimizer and iteration)', flush=True)
    cmd += extra
    print(f'Multi climbing: {len(motions)} motions, {args.num_envs} envs, fixed round-robin assignment',flush=True)
    for i,(motion,length) in enumerate(zip(motions,lengths)):
        count=args.num_envs//len(motions)+(i<args.num_envs%len(motions))
        print(f'  {motion.name}: {length} steps, {count} envs',flush=True)
    print(f'Terrain: {terrain}\nContact: {args.contact_enabled}; randomization: {args.randomization_mode}',flush=True)
    print(f'Obstacle scale: {args.randomize_object_scale}, XYZ factors {scale_range}; excluded links: {excluded_links}; bottom-center anchor', flush=True)
    print(f'Trajectory augmentation: {args.randomize_trajectory}; IK validation: {args.validate_trajectory}; original fraction: {args.trajectory_original_reference_fraction}', flush=True)
    print(f'Video: {args.video_enabled}, env {args.video_record_env_id} -> {motions[args.video_record_env_id % len(motions)].name}, {args.video_width}x{args.video_height}, every {args.video_interval} episodes',flush=True)
    if args.dry_run:
        visible = {k:env[k] for k in [f[1] for f in fields]+['MOTION_FILE','CONTACT_FILE','OBJECT_URDF_FILE','RANDOMIZATION_MODE']}
        print('DRY RUN — no simulation/training started\n'+shlex.join(['env',*[f'{k}={v}' for k,v in visible.items()],*cmd]),flush=True)
        return 0
    os.execvpe(cmd[0],cmd,env)


if __name__ == '__main__':
    try: sys.exit(main())
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f'Preflight failed: {e}',file=sys.stderr);sys.exit(2)

PYTHON
