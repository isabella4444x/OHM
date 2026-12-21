"""Multi-expert scheduling, paired motion sampling and task-isolated replay."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import os
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from threading import Event
import re

from ohm.distill.dagger.buffer import DAggerReplayBuffer

MOTION = '--command.setup-terms.motion-command.params.motion-config.motion-files'
CONTACT = '--command.setup-terms.motion-command.params.motion-config.contact-files'
OBJECT = '--robot.object.object_urdf_path'
ENV = '--env-class'


def load_groups(path, *, project_root, num_envs):
    """Paths are relative to the OHM root, independent of manifest location."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict) or set(raw) != {'groups'}:
        raise ValueError('Manifest must contain exactly a groups list')
    groups = raw['groups']
    if not isinstance(groups, list) or not groups:
        raise ValueError('groups must be a nonempty list')
    names, result = set(), []
    allowed = {'name', 'expert_checkpoint', 'motion_files', 'contact_files',
               'object_urdf', 'object_pointcloud', 'motions_per_epoch', 'task_type', 'env_spacing'}

    def file(value):
        if not isinstance(value, str) or not value:
            raise ValueError('Expected a nonempty file path')
        p = Path(value).expanduser()
        p = p if p.is_absolute() else Path(project_root) / p
        if not p.is_file():
            raise FileNotFoundError(p)
        return str(p.resolve())

    for group in groups:
        if not isinstance(group, dict) or set(group) - allowed:
            raise ValueError(f'Invalid group fields: {group}')
        g = dict(group)
        if 'env_spacing' in g and not (0 < float(g['env_spacing']) < 1000):
            raise ValueError('env_spacing must be positive and finite')
        name = g.get('name', '')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) or name in names:
            raise ValueError(f'Invalid or duplicate group name: {name!r}')
        names.add(name)
        if g.get('task_type', 'object_interaction') not in {'object_interaction', 'climbing', 'sitting'}:
            raise ValueError('Supported task types: object_interaction, climbing, sitting')
        g['expert_checkpoint'] = file(g['expert_checkpoint'])
        g['object_urdf'] = file(g['object_urdf'])
        motions = g.get('motion_files')
        if not isinstance(motions, list) or not motions or len(set(motions)) != len(motions):
            raise ValueError(f'{name}: motion_files must be a nonempty unique list')
        contacts = g.get('contact_files')
        if contacts is None:
            if any('/converted_res/' not in p for p in motions):
                raise ValueError(f'{name}: explicit contact_files required')
            contacts = [p.replace('/converted_res/', '/contact_res/') for p in motions]
        if not isinstance(contacts, list) or len(contacts) != len(motions):
            raise ValueError(f'{name}: motion/contact lengths differ')
        g['motion_files'] = [file(p) for p in motions]
        g['contact_files'] = [file(p) for p in contacts]
        # Empty PC list lets the existing state builder sample the group's URDF meshes.
        g['object_pointcloud'] = file(g['object_pointcloud']) if g.get('object_pointcloud') else None
        count = g.get('motions_per_epoch', 0)
        if type(count) is not int or not 0 <= count <= len(motions):
            raise ValueError(f'{name}: motions_per_epoch must be 0..{len(motions)}')
        if (count or len(motions)) > num_envs:
            raise ValueError(f'{name}: selected motions exceed NUM_ENVS; increase it or set motions_per_epoch')
        g['motions_per_epoch'] = count
        result.append(g)
    return result


def select_motions(group, *, seed, epoch, group_index):
    indices = list(range(len(group['motion_files'])))
    if group.get("task_type") == "object_interaction" and group.get("motions_per_epoch") == 2 and len(indices)==5 and os.getenv("OHM_ROTATE_SEEN")=="1":
        random.Random(seed + group_index).shuffle(indices)
        start = 2*(epoch//4)
        return [indices[(start+i)%5] for i in range(2)]
    random.Random(seed + 1_000_003 * (epoch + 1) + 10007 * group_index).shuffle(indices)
    count = group['motions_per_epoch'] or len(indices)
    return indices[:count]


def group_overrides(base, group, indices):
    task_type = group.get('task_type', 'object_interaction')
    owned = {MOTION, CONTACT, OBJECT, ENV}
    scene = '--simulator.config.scene.ego-pointcloud.'
    aug = '--command.setup-terms.motion-command.params.motion-config.randomize-trajectory'
    overrides = {}
    if task_type in ('sitting','climbing'):
        overrides = {scene+'include-terrain':'True',scene+'include-rigid-objects':'True',
                     '--simulator.config.randomize-object-scale':'False'}
        if task_type == 'sitting':
            overrides[aug]='False'
            overrides['--simulator.config.scene.replicate-physics']='False'
        owned.update(overrides)
    if 'env_spacing' in group:
        owned.add('--simulator.config.scene.env-spacing')
    result, skip = [], False
    for token in base:
        if skip:
            skip = False
            continue
        if token.split('=', 1)[0] in owned:
            skip = '=' not in token
            continue
        result.append(token)
    env_class = {
        'climbing': 'ohm.rl.envs.wbt.wbt_pointcloud_manager_multi.WholeBodyTrackingPointCloudManagerMulti',
        'sitting': 'ohm.rl.envs.wbt.wbt_pointcloud_manager_multi.WholeBodyTrackingPointCloudManagerMulti',
        'object_interaction': 'ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti',
    }[task_type]
    result += [ENV, env_class,
               OBJECT, group['object_urdf'],
               MOTION, repr([group['motion_files'][i] for i in indices]),
               CONTACT, repr([group['contact_files'][i] for i in indices])]
    if task_type in {'climbing', 'sitting'}:
        result += ['--robot.object.is_terrain', 'True']
    for flag,value in overrides.items():
        result += [flag,value]
    if 'env_spacing' in group:
        result += ['--simulator.config.scene.env-spacing', str(group['env_spacing'])]
    return result


class GroupedReplayBuffer(DAggerReplayBuffer):
    """Equal capacity quotas prevent later experts from evicting earlier ones.

    Replacement sampling is uniform over nonempty groups, then over that
    group's temporal windows. Fresh mode still visits each window once/pass.
    The flattened view shares arrays with partitions; it does not copy tensors.
    """
    def __init__(self, capacity, seed, names):
        super().__init__(capacity, seed)
        if capacity < len(names):
            raise ValueError('buffer_capacity must be >= number of groups')
        self.groups = {name: DAggerReplayBuffer(capacity // len(names) + (i < capacity % len(names)), seed + i)
                       for i, name in enumerate(names)}
        self._episode_groups = []

    def clear(self):
        super().clear()
        for buffer in self.groups.values():
            buffer.clear()
        self._episode_groups = []

    def empty_like(self):
        return GroupedReplayBuffer(self.capacity, 42, list(self.groups))

    def retain_fraction_from(self, source, fraction, seed):
        if set(source.groups) != set(self.groups):
            raise ValueError("Replay groups differ between collection and history")
        retained_steps = retained_episodes = 0
        controller_totals = {
            f"buffer_retained_{controller}_{unit}": 0
            for controller in ("expert", "student", "mixed", "offline")
            for unit in ("steps", "episodes")
        }
        for index, name in enumerate(self.groups):
            stats = self.groups[name].retain_fraction_from(
                source.groups[name], fraction, seed + index
            )
            retained_steps += int(stats["buffer_retained_steps"])
            retained_episodes += int(stats["buffer_retained_episodes"])
            for key in controller_totals:
                controller_totals[key] += int(stats[key])
        self.refresh()
        return {
            "buffer_retained_steps": retained_steps,
            "buffer_retained_episodes": retained_episodes,
            "buffer_retained_step_fraction": retained_steps / max(len(source), 1),
            **controller_totals,
        }

    def add_episode(self, *args, **kwargs):
        raise RuntimeError("Add episodes to the matching expert-group partition")

    def refresh(self):
        super().clear()
        self._episode_groups = []
        for name, buffer in self.groups.items():
            for episode, provenance, controller in buffer.episode_records:
                self._episodes.append(episode)
                self._episode_provenance.append(provenance)
                self._episode_rollout_controllers.append(controller)
                self._episode_groups.append(name)
            self._num_steps += len(buffer)

    def sample_batch(self, batch_size, **kwargs):
        if kwargs.get('windows') is None:
            candidates = self.window_candidates(**{k: kwargs[k] for k in
                ('horizon', 'n_obs_steps', 'n_action_steps', 'future_cond_offsets') if k in kwargs})
            by_group = {}
            for window in candidates:
                by_group.setdefault(self._episode_groups[window[0]], []).append(window)
            if not by_group:
                raise RuntimeError('Multi-expert replay has no sampleable windows')
            names = list(by_group)
            kwargs['windows'] = [self._rng.choice(by_group[self._rng.choice(names)]) for _ in range(batch_size)]
        return super().sample_batch(batch_size, **kwargs)

    def summary(self):
        return {**super().summary(), **{f'replay/{name}/steps': len(buffer) for name, buffer in self.groups.items()}}


def make_rounds(*, api, trainer, args, dagger_cfg, expert_overrides, groups):
    """Adapt the existing isolated workers; keep one student/optimizer/EMA."""
    root = Path(args.output_dir)

    def group_args(group, index):
        values = vars(args).copy()
        values.update(expert_checkpoint=group['expert_checkpoint'],
                      object_pointcloud_path=[Path(group['object_pointcloud'])] if group['object_pointcloud'] else [],
                      output_dir=root / 'groups' / group['name'],
                      checkpoint_dir=root / 'checkpoints',
                      seed=int(args.seed) + 10007 * index)
        local = argparse.Namespace(**values)
        local.output_dir.mkdir(parents=True, exist_ok=True)
        return local

    def collect(epoch, replay):
        if args.expert_schedule == 'all' or epoch < 0:
            active = list(range(len(groups)))
        elif args.expert_schedule == 'balanced_tasks':
            active = []
            for task in ('sitting','climbing','object_interaction'):
                ids = [i for i,g in enumerate(groups) if g.get('task_type') == task]
                if not ids:
                    raise ValueError('Missing task: '+task)
                count = min(2,len(ids))
                active.extend(ids[(epoch*count+k)%len(ids)] for k in range(count))
        elif args.expert_schedule == 'round_robin_2':
            active = [(2 * epoch + offset) % len(groups) for offset in range(min(2, len(groups)))]
        elif args.expert_schedule == 'alternating_half':
            # Alternate disjoint halves; every group is collected over two epochs.
            half = (len(groups) + 1) // 2
            start = (epoch % 2) * half
            active = list(range(start, min(start + half, len(groups))))
        else:
            active = [epoch % len(groups)]
        results = {}
        mode = os.environ.get('EXPERT_WORKER_MODE', 'within_group')
        if mode not in {'within_group', 'across_groups'}:
            raise ValueError('EXPERT_WORKER_MODE must be within_group or across_groups')
        def collect_group(index, device=None):
            group = groups[index]
            local = group_args(group, index)
            selected = select_motions(group, seed=args.seed, epoch=epoch, group_index=index)
            overrides = group_overrides(expert_overrides, group, selected)
            # Selection/order is already paired and deterministic in the parent.
            cfg = replace(dagger_cfg, seed=local.seed, shuffle_seqs=False)
            if device is not None:
                local.collection_slot = list(dagger_cfg.worker_devices).index(device)
                local.num_workers = 1
                local.device = device
                cfg = replace(cfg, num_workers=1, worker_devices=(device,))
            started = time.monotonic()
            collector = api.make_isolated_collection_round(trainer=trainer, args=local,
                        dagger_cfg=cfg, expert_overrides=overrides)
            print(f"[MultiExpert] epoch={epoch} group={group['name']} device={device} motions={selected}", flush=True)
            for attempt in range(3):
                try:
                    metrics = collector(epoch, replay.groups[group['name']])
                    break
                except RuntimeError as error:
                    if "Transient Isaac GPU startup failure" not in str(error) or attempt == 2:
                        raise
                    delay = 30 * (attempt + 1)
                    print(
                        f"[MultiExpert] transient Isaac GPU startup failure for "
                        f"{group['name']} on {device}; retry {attempt + 2}/3 "
                        f"after {delay}s: {error}", flush=True,
                    )
                    time.sleep(delay)
            metrics['motion_indices'] = selected
            if int(metrics['collected_steps']) <= 0 or not len(replay.groups[group['name']]):
                raise RuntimeError(f"Group {group['name']} collected no usable data")
            metrics['collection_wall_seconds'] = time.monotonic() - started
            print(f"[MultiExpert] done group={group['name']} device={device} steps={metrics['collected_steps']}", flush=True)
            return group['name'], metrics
        if mode == 'across_groups':
            devices = list(dagger_cfg.worker_devices)
            if len(devices) != dagger_cfg.num_workers or len(set(devices)) != len(devices):
                raise ValueError('across_groups needs one distinct worker device per worker')
            pending, failed = Queue(), Event()
            for index in active:
                pending.put(index)
            def run_slot(device):
                completed = []
                while not failed.is_set():
                    try:
                        index = pending.get_nowait()
                    except Empty:
                        break
                    try:
                        completed.append(collect_group(index, device))
                    except BaseException:
                        failed.set()
                        raise
                return completed
            # Threads only supervise isolated simulator subprocesses. Each device
            # has one slot; each replay partition has exactly one writer. Student
            # weights remain unchanged until all slots finish this collection.
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                futures = [pool.submit(run_slot, device) for device in devices]
                for future in futures:
                    results.update(future.result())
            results = {groups[i]['name']: results[groups[i]['name']] for i in active}
        else:
            for index in active:
                name, metrics = collect_group(index)
                results[name] = metrics
        replay.refresh()
        merged = {'expert_schedule': args.expert_schedule, 'expert_worker_mode': mode, 'expert_groups': results,
                  'active_expert_groups': list(results), 'collected_steps': 0,
                  'collection_target_steps': 0, 'saved_episodes': 0, 'executed_actions': 0,
                  'discarded_steps': 0, 'discarded_episodes': 0,
                  'collection_sim_steps': 0, 'video_path': None,
                  'expert_probability': dagger_cfg.expert_probability(max(epoch, 0))}
        for key in ('collected_steps', 'collection_target_steps', 'saved_episodes', 'executed_actions',
                    'discarded_steps', 'discarded_episodes', 'collection_sim_steps'):
            merged[key] = sum(int(m.get(key, 0)) for m in results.values())
        merged['expert_execution_fraction'] = sum(m.get('expert_execution_fraction', 0) * m.get('executed_actions', 0)
                for m in results.values()) / max(1, merged['executed_actions'])
        merged['video_path'] = next((m.get('video_path') for m in results.values() if m.get('video_path')), None)
        for name, metrics in results.items():
            merged[f'collection/{name}/steps'] = metrics['collected_steps']
        with (root / 'multi_expert_collection.jsonl').open('a') as handle:
            handle.write(json.dumps({'epoch': epoch, **merged}) + '\n')
        return merged

    def evaluate(epoch):
        devices = list(dagger_cfg.worker_devices)
        parallel = os.environ.get("OHM_PARALLEL_EVAL") == "1" and len(devices) > 1

        def run_group(index, device=None):
            group = groups[index]
            local = group_args(group, index)
            local.num_envs = max(local.num_envs, len(group["motion_files"]))
            cfg = dagger_cfg
            if device is not None:
                local.device = device
                local.num_workers = 1
                local.worker_device = [device]
                cfg = replace(cfg, num_workers=1, worker_devices=(device,))
            evaluator = api.make_isolated_evaluation_round(
                args=local, dagger_cfg=cfg,
                expert_overrides=group_overrides(expert_overrides, group, list(range(len(group["motion_files"])))))
            print(f"[Eval] epoch={epoch+1} group={group['name']} device={device or local.device}", flush=True)
            return evaluator(epoch)

        if parallel:
            if len(set(devices)) != len(devices):
                raise ValueError("Parallel evaluation requires distinct worker devices")
            pending = Queue()
            for index in range(len(groups)):
                pending.put(index)
            stop = Event()

            def run_device(device):
                completed = {}
                while not stop.is_set():
                    try:
                        index = pending.get_nowait()
                    except Empty:
                        break
                    try:
                        completed[index] = run_group(index, device)
                    except BaseException:
                        stop.set()
                        raise
                return completed

            ordered = {}
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                futures = [pool.submit(run_device, device) for device in devices]
                for future in futures:
                    ordered.update(future.result())
            results = {g["name"]: ordered[i] for i,g in enumerate(groups)}
        else:
            results = {g["name"]: run_group(i) for i,g in enumerate(groups)}
        merged = {'eval/groups': results}
        for key in ('eval/success_rate', 'eval/completion_ratio', 'eval/mean_return'):
            merged[key] = sum(float(m[key]) for m in results.values()) / len(results)
        for name, metrics in results.items():
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    merged[f'eval/{name}/{key.removeprefix("eval/")}'] = value
        with (root / 'eval_metrics.jsonl').open('a') as handle:
            handle.write(json.dumps({'epoch': epoch, **merged}) + '\n')
        return merged

    return collect, evaluate
