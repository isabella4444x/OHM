from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmark_dp3 import Thresholds, build_jobs, build_parser, command_recompute, summarize_raw


class RecomputeTest(unittest.TestCase):
    def test_use_contact_mismatch_terminate_accepts_explicit_bool(self) -> None:
        parser = build_parser()
        enabled = parser.parse_args(
            ["recompute", "--input", "raw.json", "--use_contact_mismatch_terminate=True"]
        )
        disabled = parser.parse_args(
            ["recompute", "--input", "raw.json", "--use_contact_mismatch_terminate=False"]
        )
        self.assertTrue(enabled.use_contact_mismatch_terminate)
        self.assertFalse(disabled.use_contact_mismatch_terminate)

    def test_video_cli_matches_vid2dex_style(self) -> None:
        args = build_parser().parse_args([
            "run",
            "--manifest", "manifest.json",
            "--output-dir", "output",
            "--video",
            "--video-length", "120",
            "--video-interval", "5",
        ])
        self.assertTrue(args.video)
        self.assertEqual(args.video_length, 120)
        self.assertEqual(args.video_interval, 5)

    def _write_raw(self, path: Path) -> None:
        shape = (5, 1)
        zeros = np.zeros(shape, dtype=np.float32)
        arrays = {
            "reward": np.ones(shape, dtype=np.float32),
            "done": np.zeros(shape, dtype=bool),
            "motion_wrapped": np.asarray([[0], [0], [0], [0], [1]], dtype=bool),
            "motion_id": np.zeros(shape, dtype=np.int64),
            "source_motion_id": np.full(shape, 7, dtype=np.int64),
            "motion_timestep": np.arange(5, dtype=np.int64)[:, None],
            "reference_height_error_m": zeros,
            "reference_gravity_z_error": zeros,
            "reference_rotation_error_rad": zeros,
            "key_body_height_error_max_m": zeros,
            "object_translation_error_m": np.asarray([[0.0], [0.1], [0.3], [0.1], [0.0]]),
            "object_rotation_error_rad": zeros,
            "nan_condition": np.zeros(shape, dtype=bool),
            "robot_root_height_m": np.ones(shape, dtype=np.float32),
            "robot_tilt_rad": zeros,
            "contact_mismatch_fraction": np.asarray([[0.0], [0.2], [0.2], [0.2], [0.0]]),
            "contact_mismatch_any": np.asarray([[0], [1], [1], [1], [0]], dtype=bool),
            "action_delta_rms": np.full(shape, 0.05, dtype=np.float32),
        }
        metadata = {
            "format": "ohm.dp3_benchmark_raw.v2",
            "num_envs": 1,
            "contact_mismatch_available": True,
        }
        np.savez_compressed(path, **arrays, metadata_json=np.asarray(json.dumps(metadata)))

    def test_thresholds_are_recomputed_from_raw(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / "raw.npz"
            self._write_raw(raw_path)
            default_profile = summarize_raw(raw_path, Thresholds(), False)
            strict = summarize_raw(
                raw_path,
                Thresholds(
                    object_translation_m=0.25,
                    consecutive_failure_steps=1,
                    min_failure_step=0,
                ),
                False,
            )
            relaxed = summarize_raw(
                raw_path,
                Thresholds(
                    object_translation_m=0.40,
                    consecutive_failure_steps=1,
                    min_failure_step=0,
                ),
                False,
            )
            consecutive = summarize_raw(
                raw_path,
                Thresholds(
                    object_translation_m=0.25,
                    consecutive_failure_steps=2,
                    min_failure_step=0,
                ),
                False,
            )
        self.assertEqual(strict["summary"]["success_rate"], 0.0)
        self.assertEqual(default_profile["summary"]["success_rate"], 1.0)
        self.assertAlmostEqual(strict["summary"]["mean_pre_termination_length"], 2.0)
        self.assertAlmostEqual(strict["summary"]["mean_pre_termination_ratio"], 0.4)
        self.assertEqual(relaxed["summary"]["success_rate"], 1.0)
        self.assertEqual(consecutive["summary"]["success_rate"], 1.0)
        self.assertEqual(relaxed["by_source"]["7"]["episodes"], 1)
        self.assertAlmostEqual(
            relaxed["summary"]["mean_action_delta_rms_before_termination"], 0.05
        )

    def test_contact_mismatch_can_terminate_offline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / "raw.npz"
            self._write_raw(raw_path)
            result = summarize_raw(
                raw_path,
                Thresholds(
                    object_translation_m=0.40,
                    use_contact_mismatch_terminate=True,
                    contact_mismatch_fraction=0.0,
                    contact_mismatch_consecutive_steps=3,
                    min_failure_step=0,
                ),
                False,
            )
        episode = result["episodes"][0]
        self.assertEqual(episode["first_termination_step"], 3)
        self.assertEqual(episode["termination_reason"], "contact_mismatch")
        self.assertEqual(episode["pre_termination_length"], 3)
        self.assertAlmostEqual(episode["pre_termination_ratio"], 0.6)

    def test_jobs_are_distributed_across_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "methods": {"student": {"checkpoint": "student.ckpt"}},
                        "groups": {
                            "seen": [
                                {"name": "a", "motion_files": ["a.npz"]},
                                {"name": "b", "motion_files": ["b.npz"]},
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                manifest=str(manifest_path),
                method=None,
                checkpoint=None,
                gpus="2,5",
                output_dir=str(root / "output"),
                num_envs=None,
                num_eval_steps=None,
                video=True,
                video_length=120,
                video_interval=5,
            )
            _, jobs = build_jobs(args)
        self.assertEqual([job.gpu for job in jobs], ["2", "5"])
        self.assertTrue(all(job.options["video_enabled"] for job in jobs))
        self.assertTrue(all(job.options["video_length"] == 120 for job in jobs))
        self.assertTrue(all(job.options["video_interval"] == 5 for job in jobs))

    def test_recompute_command_writes_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / "raw.npz"
            self._write_raw(raw_path)
            input_path = root / "benchmark_results.json"
            output_path = root / "recomputed.json"
            input_path.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "key": "student/seen/a",
                                "status": "success",
                                "method": "student",
                                "group": "seen",
                                "case": "a",
                                "raw_trace_npz": str(raw_path),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                input=str(input_path),
                output=str(output_path),
                nan_terminate=True,
                robot_root_height_min_m=0.30,
                robot_tilt_max_rad=1.0471975512,
                reference_height_m=0.5,
                reference_gravity_z=0.8,
                key_body_height_m=0.25,
                object_translation_m=0.25,
                object_rotation_rad=0.8,
                use_contact_mismatch_terminate=False,
                contact_mismatch_fraction=0.0,
                contact_mismatch_consecutive_steps=3,
                consecutive_failure_steps=1,
                min_failure_step=0,
                include_partial=False,
            )
            self.assertEqual(command_recompute(args), 0)
            recomputed = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(recomputed["summary"]["total_benchmark_episodes"], 1)
        self.assertAlmostEqual(recomputed["summary"]["mean_pre_termination_length"], 2.0)
        self.assertAlmostEqual(recomputed["summary"]["mean_pre_termination_ratio"], 0.4)
        self.assertIn("seen", recomputed["group_summaries"])
        result = recomputed["results"]["student/seen/a"]
        self.assertAlmostEqual(
            result["benchmark_metrics"]["benchmark/mean_pre_termination_length"],
            2.0,
        )
        self.assertAlmostEqual(
            result["benchmark_metrics"]["benchmark/mean_pre_termination_ratio"],
            0.4,
        )


if __name__ == "__main__":
    unittest.main()
