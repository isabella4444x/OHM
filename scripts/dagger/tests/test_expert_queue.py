import argparse
from dataclasses import replace
import os
import threading
from unittest.mock import Mock, patch
from test_multi_expert import MultiExpertTests, episode
from ohm.distill.dagger.config import DAggerConfig
from ohm.distill.dagger.multi_expert import make_rounds, GroupedReplayBuffer

class ExpertQueueTests(MultiExpertTests):
    def test_three_and_four_slots_cover_groups_once(self):
        for workers in (3,4):
            seen = []
            def factory(**kw):
                def collect(epoch, replay):
                    seen.append(kw['args'].expert_checkpoint)
                    replay.add_episode(episode(1))
                    return {'collected_steps':4,'collection_target_steps':2000}
                return collect
            args = argparse.Namespace(output_dir=self.root,seed=42,num_envs=2,expert_schedule='all')
            cfg = replace(DAggerConfig(),num_workers=workers,worker_devices=tuple(f'cuda:{i}' for i in range(workers)),steps_per_epoch=2000)
            replay = GroupedReplayBuffer(24,42,[g['name'] for g in self.groups])
            collect,_ = make_rounds(api=argparse.Namespace(make_isolated_collection_round=factory),trainer=Mock(),args=args,dagger_cfg=cfg,expert_overrides=[],groups=self.groups)
            with patch.dict(os.environ,EXPERT_WORKER_MODE='across_groups'):
                result=collect(0,replay)
            self.assertEqual(len(seen),len(self.groups))
            self.assertEqual(len(set(seen)),len(self.groups))
            self.assertEqual(result['collection_target_steps'],6000)

    def test_parallel_groups_keep_budget_device_and_replay_isolation(self):
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        seen = []
        def factory(**kw):
            cfg = kw['dagger_cfg']
            self.assertEqual(cfg.num_workers, 1)
            self.assertEqual(kw['args'].collection_slot, int(cfg.worker_devices[0].split(':')[1]))
            self.assertEqual(cfg.steps_per_epoch, 2000)
            def collect(epoch, replay):
                with lock:
                    order = len(seen)
                    seen.append((kw['args'].expert_checkpoint, cfg.worker_devices[0]))
                if order < 2:
                    barrier.wait()
                replay.add_episode(episode(order + 1))
                return {'collected_steps': 4, 'collection_target_steps': 2000}
            return collect
        args = argparse.Namespace(output_dir=self.root, seed=42, num_envs=2, expert_schedule='all')
        cfg = replace(DAggerConfig(), num_workers=2, worker_devices=('cuda:0','cuda:1'), steps_per_epoch=2000)
        replay = GroupedReplayBuffer(24, 42, [g['name'] for g in self.groups])
        collect, _ = make_rounds(api=argparse.Namespace(make_isolated_collection_round=factory), trainer=Mock(), args=args, dagger_cfg=cfg, expert_overrides=[], groups=self.groups)
        with patch.dict(os.environ, EXPERT_WORKER_MODE='across_groups'):
            result = collect(0,replay)
        self.assertEqual(len(seen),3)
        self.assertNotEqual(seen[0][1],seen[1][1])
        self.assertEqual(len({x[0] for x in seen}),3)
        self.assertEqual(result['collection_target_steps'],6000)
        self.assertTrue(all(len(b)==4 for b in replay.groups.values()))
