"""CPU tests: python -m unittest discover -s scripts/dagger/tests -v."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from ohm.distill.dagger.buffer import REQUIRED_FIELDS
from ohm.distill.dagger.config import DAggerConfig
from ohm.distill.dagger.multi_expert import (
    GroupedReplayBuffer, load_groups, select_motions, group_overrides, make_rounds,
    MOTION, CONTACT, OBJECT,
)


def episode(value, length=4):
    return {key: np.full((length, 2), value, dtype=np.float32) for key in REQUIRED_FIELDS}


class MultiExpertTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.groups = []
        for name in ('largebox', 'smallbox', 'trashcan'):
            paths = []
            for i in range(6):
                p = self.root / f'{name}_{i}'
                p.touch()
                paths.append(str(p))
            self.groups.append(dict(name=name, expert_checkpoint=paths[0], object_urdf=paths[1],
                 motion_files=paths[2:4], contact_files=paths[4:6], motions_per_epoch=0))
        self.manifest = self.root / 'groups.json'
        self.manifest.write_text(json.dumps({'groups': self.groups}))
        self.groups = load_groups(self.manifest, project_root=self.root, num_envs=2)

    def test_manifest_rejects_missing_and_misaligned_inputs(self):
        for mutate in (lambda g: g.update(expert_checkpoint='absent'),
                       lambda g: g.update(contact_files=[]),
                       lambda g: g.update(task_type='robot_only'),
                       lambda g: g.update(motions_per_epoch=3)):
            raw = json.loads(self.manifest.read_text())
            mutate(raw['groups'][0])
            self.manifest.write_text(json.dumps(raw))
            with self.assertRaises((ValueError, FileNotFoundError)):
                load_groups(self.manifest, project_root=self.root, num_envs=2)
            self.manifest.write_text(json.dumps({'groups': self.groups}))

    def test_paired_subset_and_authoritative_overrides(self):
        g = dict(self.groups[0], motions_per_epoch=1)
        selected = select_motions(g, seed=7, epoch=3, group_index=0)
        self.assertEqual(selected, select_motions(g, seed=7, epoch=3, group_index=0))
        base = [MOTION, "['wrong']", OBJECT + '=wrong', '--other', 'True']
        overrides = group_overrides(base, g, selected)
        self.assertEqual(overrides.count(MOTION), 1)
        self.assertEqual(overrides[overrides.index(CONTACT)+1], repr([g['contact_files'][selected[0]]]))
        self.assertEqual(base[1], "['wrong']")

    def test_group_quotas_and_uniform_group_sampling(self):
        replay = GroupedReplayBuffer(12, 42, ['a', 'b'])
        replay.groups['a'].add_episode(episode(1, 2))
        for _ in range(10):
            replay.groups['b'].add_episode(episode(2, 6))
        replay.refresh()
        self.assertEqual(len(replay.groups['a']), 2)
        self.assertLessEqual(len(replay), 12)
        batch = replay.sample_batch(1000, horizon=1, n_obs_steps=1, n_action_steps=1)
        frac = float((batch['action'] == 1).float().mean())
        self.assertTrue(0.42 < frac < 0.58, frac)
        windows = replay.window_candidates(horizon=1, n_obs_steps=1, n_action_steps=1)
        self.assertEqual(len(windows), 8)
        replay.clear()
        self.assertEqual(len(replay), 0)
        self.assertTrue(all(len(b) == 0 for b in replay.groups.values()))

    def rounds(self, schedule):
        calls = []
        def factory(**kw):
            def collect(epoch, replay):
                calls.append((epoch, kw))
                replay.add_episode(episode(len(calls)))
                return {'collected_steps': 4, 'collection_target_steps': 4}
            return collect
        api = argparse.Namespace(make_isolated_collection_round=factory,
            make_isolated_evaluation_round=lambda **kw: lambda epoch: {
                'eval/success_rate': 0.5, 'eval/completion_ratio': 0.7, 'eval/mean_return': 1.0})
        args = argparse.Namespace(output_dir=self.root, seed=42, num_envs=2, expert_schedule=schedule)
        trainer = Mock()
        collect, evaluate = make_rounds(api=api, trainer=trainer, args=args,
            dagger_cfg=replace(DAggerConfig(), steps_per_epoch=4), expert_overrides=[], groups=self.groups)
        replay = GroupedReplayBuffer(24, 42, [g['name'] for g in self.groups])
        return collect, evaluate, replay, calls, trainer

    def test_all_collects_every_group_before_returning_for_update(self):
        collect, evaluate, replay, calls, trainer = self.rounds('all')
        result = collect(0, replay)
        self.assertEqual(result['collected_steps'], 12)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(replay), 12)
        trainer.update_student.assert_not_called()
        self.assertEqual({kw['args'].checkpoint_dir for _, kw in calls}, {self.root/'checkpoints'})
        self.assertEqual(evaluate(0)['eval/success_rate'], 0.5)

    def test_round_robin_and_bootstrap(self):
        collect, _, replay, calls, _ = self.rounds('round_robin')
        collect(-1, replay)
        self.assertEqual(len(calls), 3)
        for epoch in range(4):
            result = collect(epoch, replay)
            self.assertEqual(result['active_expert_groups'], [self.groups[epoch % 3]['name']])
        self.assertEqual(len(calls), 7)
        self.assertTrue(all(len(b) > 0 for b in replay.groups.values()))


if __name__ == '__main__':
    unittest.main()
