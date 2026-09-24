#!/usr/bin/env python3
"""Headless per-sequence retarget -> convert -> contact, with bounded subprocess pools."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import xml.etree.ElementTree as ET
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    'lafan': ('lafan', 'robot_only/lafan', 'robot_only', 'lafan'),
    'amass': ('amass_smplx_processed', 'robot_only/amass_smplx', 'robot_only', 'smplx'),
    'climbing': ('climb', 'climbing/mocap_climb', 'climbing', 'mocap'),
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DEFAULTS)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--file-list', '--motion-files', '--motion_files', nargs='+', help='Sequence basenames (extensions optional); climbing uses directory names')
    selection.add_argument('--all', action='store_true', help='Discover all sequences in RAW_DATA_DIR')
    p.add_argument('--max-workers', type=positive, default=positive(os.getenv('MAX_WORKERS', '8')))
    p.add_argument('--postprocess-workers', type=positive, default=positive(os.getenv('POSTPROCESS_WORKERS', '8')))
    p.add_argument('--postprocess-only', '--postprocess_only', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--overwrite', action='store_true')
    mode.add_argument('--skip-exist', '--skip_exist', action='store_true', help='Default: reuse completed outputs')
    p.add_argument('--skip-error', '--skip_error', action='store_true', help='Continue after failures, report them, and exit successfully')
    p.add_argument('--dry-run', action='store_true', help='Print commands without writing or running them')
    for key in ('raw-data-dir', 'qpos-dir', 'wbt-dir', 'contact-dir', 'log-dir'):
        p.add_argument('--' + key)
    p.add_argument('--object-dir', default=os.getenv('OBJECT_DIR', 'assets/scenes/climb'), help='Climbing assets root, with one subdirectory per sequence')
    p.add_argument('--scene-xml-template', default=os.getenv('SCENE_XML_TEMPLATE'), help='Postprocess-only override: XML path, optionally containing {seq}')
    p.add_argument('--output-fps', type=positive, default=50)
    p.add_argument('--contact-threshold', type=float, default=0.03)
    return p


def run(argv=None):
    p = parser()
    args = p.parse_args(argv)
    os.chdir(ROOT)
    raw, qpos, output, data_format = DEFAULTS[args.dataset]
    climbing = args.dataset == 'climbing'
    if args.scene_xml_template and (not climbing or not args.postprocess_only):
        p.error('--scene-xml-template is only allowed with climbing --postprocess-only')
    if args.contact_threshold <= 0:
        p.error('--contact-threshold must be positive')
    for key, default in (
        ('raw_data_dir', f'data/retargeting/demo_data/{raw}'),
        ('qpos_dir', f'data/retargeting/demo_results/g1/{qpos}'),
        ('wbt_dir', f'data/retargeting/converted_res/{output}'),
        ('contact_dir', f'data/retargeting/contact_res/{output}'),
        ('log_dir', f'logs/retarget/{args.dataset}/{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'),
    ):
        setattr(args, key, Path(getattr(args, key) or os.getenv(key.upper(), default)).absolute())
    args.object_dir = Path(args.object_dir).absolute()
    extension = '.npy' if args.dataset == 'lafan' else '.npz'
    input_paths = {}
    if args.all:
        if not args.raw_data_dir.is_dir():
            p.error(f'Cannot discover sequences: {args.raw_data_dir} is missing (check symlinks)')
        if climbing:
            names = sorted(x.name for x in args.raw_data_dir.iterdir() if x.is_dir() and list(x.glob('*.npy')))
        else:
            names = sorted(x.stem for x in args.raw_data_dir.glob('*' + extension))
    else:
        names = []
        for value in args.file_list:
            selected = Path(value.strip().strip(',').strip('"\'').rstrip('/'))
            name = selected.name
            if not climbing and name.endswith(extension):
                name = name[:-len(extension)]
            if not name or name in ('.', '..'):
                p.error(f'Invalid sequence name: {value!r}')
            if args.dataset == 'amass':
                source = selected if selected.is_absolute() else args.raw_data_dir / selected
                if not source.name.endswith(extension):
                    source = source.with_name(source.name + extension)
                source = source.absolute()
                if name in input_paths and input_paths[name] != source:
                    p.error(f'Duplicate output basename {name}: {input_paths[name]} and {source}')
                input_paths[name] = source
            names.append(name)
        names = list(dict.fromkeys(names))
    if not names:
        p.error('No sequences selected')

    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(key, '1')
    python = sys.executable
    # Matches G1 / mocap defaults used by robot_retarget.setup_task_scene.
    scale = 1.32 / 1.78
    scale_tag = '_'.join([f'{scale:.2f}'] * 3)
    robot_urdf = ROOT / 'assets/robots/g1/g1_29dof_spherehand.urdf'
    failed = {}
    results = {}

    def paths(name):
        asset_dir = args.qpos_dir / 'scenes' / name
        scene = (Path(args.scene_xml_template.format(seq=name)).absolute() if args.scene_xml_template else
                 asset_dir / f'g1_29dof_spherehand_w_multi_boxes_scaled_{scale_tag}.xml') if climbing else ROOT / 'assets/robots/g1/g1_29dof.xml'
        stem = f'{name}_mj' if climbing else f'{name}_mj_fps{args.output_fps}'
        return {
            'raw': args.raw_data_dir / name if climbing else input_paths.get(name, args.raw_data_dir / (name + extension)),
            'qpos': args.qpos_dir / (name + ('_original.npz' if climbing else '.npz')),
            'converted': args.wbt_dir / (stem + '.npz'),
            'contact': args.contact_dir / (stem + '.npz'),
            'scene': scene, 'assets': asset_dir, 'source_assets': args.object_dir / name,
        }

    def prepare_scene(name):
        if not climbing or args.scene_xml_template or args.dry_run:
            return
        files = paths(name)
        target = files['assets']
        # A saved scene belongs to its qpos; never refresh it on a resume.
        if files['scene'].is_file() and not (args.overwrite and not args.postprocess_only):
            return
        source = files['source_assets']
        required = ('multi_boxes.obj', 'multi_boxes.urdf', 'box_assets.xml', 'g1_29dof_spherehand_w_multi_boxes.xml')
        for filename in required:
            if not (source / filename).is_file():
                raise FileNotFoundError(source / filename)
        shutil.copytree(source, target, dirs_exist_ok=True)
        # Legacy OHM scenes retain Holosoma's meshdir. Resolve each mesh from
        # the source XML instead, preserving the actual mesh and geometry.
        for xml in target.glob('*.xml'):
            tree = ET.parse(xml)
            for compiler in tree.iter('compiler'):
                compiler.attrib.pop('meshdir', None)
            for mesh in tree.iter('mesh'):
                filename = mesh.get('file')
                if not filename:
                    continue
                relative = Path(filename)
                candidates = [relative] if relative.is_absolute() else [target / relative, source / relative]
                resolved = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
                if resolved is None:
                    raise FileNotFoundError(f'Cannot resolve mesh {filename} from {source}')
                mesh.set('file', str(resolved))
            tree.write(xml, encoding='unicode')
        # Match the non-augmented single retargeter's scale, including for
        # postprocess-only use with an original climbing qpos.
        for filename in ('box_assets.xml', 'multi_boxes.urdf'):
            tree = ET.parse(target / filename)
            for mesh in tree.iter('mesh'):
                mesh.set('scale', ' '.join([str(scale)] * 3))
            suffix = Path(filename).suffix
            tree.write(target / (Path(filename).stem + '_scaled_' + scale_tag + suffix), encoding='unicode')
        original = target / 'g1_29dof_spherehand_w_multi_boxes.xml'
        tree = ET.parse(original)
        for include in tree.iter('include'):
            if include.get('file') == 'box_assets.xml':
                include.set('file', f'box_assets_scaled_{scale_tag}.xml')
        tree.write(files['scene'], encoding='unicode')

    def command(name, stage, cmd):
        print(f'[{name}] {stage}: {shlex.join(map(str, cmd))}', flush=True)
        if args.dry_run:
            return
        log = args.log_dir / f'{name}.{stage}.log'
        with log.open('w') as stream:
            subprocess.run(list(map(str, cmd)), env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def retarget(name):
        files = paths(name)
        if args.postprocess_only:
            prepare_scene(name)
            return False
        if files['qpos'].is_file() and not args.overwrite:
            prepare_scene(name)
            print(f'[{name}] reuse qpos', flush=True)
            return False
        if not args.dry_run:
            if not files['raw'].exists():
                raise FileNotFoundError(f'Missing input: {files["raw"]} (check symlink target)')
            if climbing:
                motions = list(files['raw'].glob('*.npy'))
                if len(motions) != 1:
                    raise ValueError(f'{files["raw"]}: expected exactly one mocap .npy, found {len(motions)}')
                for filename in ('multi_boxes.obj', 'multi_boxes.urdf', 'box_assets.xml', 'g1_29dof_spherehand_w_multi_boxes.xml'):
                    if not (files['source_assets'] / filename).is_file():
                        raise FileNotFoundError(files['source_assets'] / filename)
        prepare_scene(name)
        cmd = [python, '-m', 'ohm.retarget.examples.robot_retarget', '--task-type', 'climbing' if climbing else 'robot_only',
               '--robot', 'g1', '--data-format', data_format, '--data-path', files['raw'].parent if args.dataset == 'amass' else args.raw_data_dir,
               '--task-name', name, '--save-dir', args.qpos_dir]
        if climbing:
            cmd += ['--task-config.object-name', 'multi_boxes', '--task-config.object-dir', files['assets'], '--robot-config.robot-urdf-file', robot_urdf]
        else:
            cmd += ['--task-config.ground-range', '-10', '10']
            if args.dataset == 'lafan':
                cmd += ['--retargeter.foot-sticking-tolerance', '0.02']
        command(name, 'retarget', cmd)
        if not args.dry_run and not files['qpos'].is_file():
            raise FileNotFoundError(f'Retarget produced no output: {files["qpos"]}')
        return True

    def postprocess(name, rebuilt):
        files = paths(name)
        if not args.dry_run:
            for key in ('qpos', 'scene'):
                if not files[key].is_file():
                    raise FileNotFoundError(f'Missing {key}: {files[key]}')
        def stale(output, *inputs):
            return not output.is_file() or any(x.is_file() and x.stat().st_mtime_ns > output.stat().st_mtime_ns for x in inputs)
        # Rebuilding an upstream stage always invalidates downstream outputs.
        previous_path = files['contact'].with_suffix('.pipeline.json')
        previous = json.loads(previous_path.read_text()) if previous_path.is_file() else {}
        changed_scene = previous.get('scene') not in (None, str(files['scene']))
        converted = args.overwrite or rebuilt or changed_scene or stale(files['converted'], files['qpos'], files['scene'])
        if climbing:
            converted = converted or stale(files['converted'], *files['assets'].glob('*.xml'))
        if converted:
            cmd = [python, '-m', 'ohm.retarget.data_conversion.convert_data_format_mj', '--input-file', files['qpos'],
                   '--data-format', data_format, '--object-name', 'multi_boxes' if climbing else 'ground',
                   '--output-fps', str(args.output_fps), '--output-name', files['converted'], '--scene-xml-path', files['scene'], '--once']
            if climbing:
                cmd += ['--robot-config.robot-urdf-file', robot_urdf]
            command(name, 'convert', cmd)
        if args.overwrite or converted or previous.get('contact_threshold') not in (None, args.contact_threshold) or stale(files['contact'], files['converted']):
            command(name, 'contact', [python, '-m', 'ohm.retarget.data_conversion.process_contact',
                    '--motion-file', files['converted'], '--output-file', files['contact'], '--scene-xml', files['scene'],
                    '--no-human-contact', '--contact-threshold', str(args.contact_threshold)])
        if not args.dry_run:
            for key in ('converted', 'contact'):
                if not files[key].is_file():
                    raise FileNotFoundError(f'Stage produced no output: {files[key]}')
            record = {key: str(value) for key, value in files.items()}
            record.update(dataset=args.dataset, output_fps=args.output_fps, contact_threshold=args.contact_threshold,
                          terrain_scale=[scale] * 3 if climbing and not args.scene_xml_template else None,
                          scene_sha256=hashlib.sha256(files['scene'].read_bytes()).hexdigest())
            manifest = files['contact'].with_suffix('.pipeline.json')
            temp = manifest.with_suffix('.json.tmp')
            temp.write_text(json.dumps(record, indent=2) + '\n')
            temp.replace(manifest)
        print(f'[{name}] complete', flush=True)

    if not args.dry_run:
        for directory in (args.qpos_dir, args.wbt_dir, args.contact_dir, args.log_dir):
            directory.mkdir(parents=True, exist_ok=True)
    # Separate bounded pools match OMOMO's two-stage batch behavior. No failed
    # retarget enters postprocessing, even if an older qpos happens to exist.
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(retarget, name): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as exc:
                failed[name] = f'retarget: {exc}'
                print(f'[{name}] FAILED {failed[name]}', flush=True)
    with ThreadPoolExecutor(max_workers=args.postprocess_workers) as pool:
        futures = {pool.submit(postprocess, name, rebuilt): name for name, rebuilt in results.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:
                failed[name] = f'postprocess: {exc}'
                print(f'[{name}] FAILED {failed[name]}', flush=True)
    summary = {'dataset': args.dataset, 'selected': names, 'succeeded': [n for n in names if n not in failed], 'failed': failed}
    if not args.dry_run:
        (args.log_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Finished: {len(names) - len(failed)}/{len(names)} succeeded; {len(failed)} failed. Logs: {args.log_dir}', flush=True)
    return 1 if failed and not args.skip_error else 0


if __name__ == '__main__':
    sys.exit(run())
