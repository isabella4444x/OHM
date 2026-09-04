from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from benchmark_dp3 import (
    Thresholds,
    _reference_robot_tilt_error_rad,
    _resolve_pc_frame_contract,
    _sequence_records_from_cases,
    _validate_output_root,
    build_jobs,
    build_parser,
    command_recompute,
    summarize_raw,
)


class RecomputeTest(unittest.TestCase):
    def test_pc_frame_contract_is_independent_of_relative_pose(self) -> None:
        cam_cfg = OmegaConf.create({"pc_frame": "cam"})
        pc_frame, coordinate_frame = _resolve_pc_frame_contract(
            cam_cfg,
            {
                "pc_frame": "cam",
                "condition_pointcloud_coordinate_frame": "ego_camera",
                "relative_pose_to_base": True,
            },
        )
        self.assertEqual((pc_frame, coordinate_frame), ("cam", "ego_camera"))

        base_cfg = OmegaConf.create({"pc_frame": "base"})
        pc_frame, coordinate_frame = _resolve_pc_frame_contract(
            base_cfg,
            {
                "pc_frame": "base",
                "condition_pointcloud_coordinate_frame": "torso",
                "relative_pose_to_base": False,
            },
        )
        self.assertEqual((pc_frame, coordinate_frame), ("base", "torso"))
        with self.assertRaisesRegex(ValueError, "does not match PC_FRAME"):
            _resolve_pc_frame_contract(base_cfg, {
                "pc_frame": "base", "condition_pointcloud_coordinate_frame": "pelvis_heading",
            })

    def test_pc_frame_contract_rejects_mismatched_dataset(self) -> None:
        with self.assertRaisesRegex(ValueError, "PC_FRAME mismatch"):
            _resolve_pc_frame_contract(
                OmegaConf.create({"pc_frame": "cam"}),
                {
                    "pc_frame": "base",
                    "condition_pointcloud_coordinate_frame": "pelvis_heading",
                },
            )

    def test_reference_robot_tilt_error_ignores_pure_yaw(self) -> None:
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        yaw_180 = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        pitch_90 = torch.tensor(
            [[0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)]],
            dtype=torch.float32,
        )
        self.assertAlmostEqual(
            float(_reference_robot_tilt_error_rad(identity, yaw_180).item()),
            0.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(_reference_robot_tilt_error_rad(identity, pitch_90).item()),
            np.pi / 2,
            places=6,
        )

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

    def _write_raw(
        self,
        path: Path,
        *,
        robot_tilt: np.ndarray | None = None,
        reference_robot_tilt_error: np.ndarray | None = None,
    ) -> None:
        shape = (5, 1)
        zeros = np.zeros(shape, dtype=np.float32)
        arrays = {
            "reward": np.ones(shape, dtype=np.float32),
            "done": np.zeros(shape, dtype=bool),
            "motion_wrapped": np.asarray([[0], [0], [0], [0], [1]], dtype=bool),
            "motion_id": np.zeros(shape, dtype=np.int64),
            "source_motion_id": np.zeros(shape, dtype=np.int64),
            "motion_timestep": np.arange(5, dtype=np.int64)[:, None],
            "reference_height_error_m": zeros,
            "reference_gravity_z_error": zeros,
            "reference_rotation_error_rad": zeros,
            "reference_robot_tilt_error_rad": (
                zeros
                if reference_robot_tilt_error is None
                else reference_robot_tilt_error
            ),
            "key_body_height_error_max_m": zeros,
            "object_translation_error_m": np.asarray([[0.0], [0.1], [0.3], [0.1], [0.0]]),
            "object_rotation_error_rad": zeros,
            "nan_condition": np.zeros(shape, dtype=bool),
            "robot_root_height_m": np.ones(shape, dtype=np.float32),
            "robot_tilt_rad": zeros if robot_tilt is None else robot_tilt,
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

    def test_default_fall_orientation_is_reference_relative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            absolute_only_path = Path(directory) / "absolute_only.npz"
            self._write_raw(
                absolute_only_path,
                robot_tilt=np.full((5, 1), np.pi, dtype=np.float32),
            )
            absolute_only = summarize_raw(absolute_only_path, Thresholds(), False)

            relative_path = Path(directory) / "relative.npz"
            self._write_raw(
                relative_path,
                reference_robot_tilt_error=np.asarray(
                    [[0.0], [0.0], [1.2], [1.2], [1.2]], dtype=np.float32
                ),
            )
            relative = summarize_raw(relative_path, Thresholds(), False)

        self.assertEqual(absolute_only["summary"]["success_rate"], 1.0)
        episode = relative["episodes"][0]
        self.assertEqual(episode["first_termination_step"], 4)
        self.assertEqual(
            episode["termination_reason"], "reference_robot_tilt_error_rad"
        )
        self.assertEqual(episode["pre_termination_length"], 4)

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
        self.assertEqual(relaxed["by_source"]["0"]["episodes"], 1)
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

    def test_results_are_split_per_motion(self) -> None:
        episodes = [
            {
                "source_motion_id": 0, "completed": True,
                "pre_termination_length": 4, "pre_termination_ratio": 0.4,
                "first_termination_step": 4, "termination_reason": "robot_tilt_rad",
                "rollout_length": 10, "reward_sum": 2.0,
            },
            {
                "source_motion_id": 1, "completed": True,
                "pre_termination_length": 8, "pre_termination_ratio": 0.8,
                "first_termination_step": 8, "termination_reason": "contact_mismatch",
                "rollout_length": 10, "reward_sum": 6.0,
            },
        ]
        records = _sequence_records_from_cases([
            {
                "status": "success", "key": "student/seen/case_a",
                "method": "student", "group": "seen", "case": "case_a",
                "motion_files": ["/motions/seq_a.npz", "/motions/seq_b.npz"],
                "raw_trace_npz": "/raw/trace.npz",
                "raw_summary": {"episodes": episodes},
            }
        ])
        self.assertEqual([record["key"] for record in records], [
            "student/seen/seq_a", "student/seen/seq_b",
        ])
        self.assertEqual(records[0]["motion_file"], "/motions/seq_a.npz")
        self.assertEqual(records[1]["source_motion_id"], 1)
        self.assertEqual(
            records[0]["benchmark_metrics"]["benchmark/mean_pre_termination_length"], 4.0
        )
        self.assertEqual(
            records[1]["benchmark_metrics"]["benchmark/mean_pre_termination_ratio"], 0.8
        )

    def test_nonempty_output_dir_requires_explicit_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "run"
            output_root.mkdir()
            _validate_output_root(output_root, False)
            (output_root / "old_result.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _validate_output_root(output_root, False)
            _validate_output_root(output_root, True)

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
                                "motion_files": ["/tmp/a.npz"],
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
                reference_robot_tilt_error_max_rad=1.0471975512,
                robot_tilt_max_rad=None,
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
        self.assertEqual(recomputed["summary"]["successful_sequences"], 1)
        self.assertIn("student/seen/a", recomputed["case_results"])
        result = recomputed["results"]["student/seen/a"]
        self.assertEqual(result["motion_file"], "/tmp/a.npz")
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
