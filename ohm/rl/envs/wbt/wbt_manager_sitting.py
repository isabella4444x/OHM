"""Sitting with paired furniture/reference randomization and shared motion storage."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch
from loguru import logger

from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager
from ohm.rl.managers.command.terms.wbt import MotionCommand
from ohm.rl.config_types.command import MotionConfig


def geometry(path):
    path = str(path).replace("/root/OHM/", str(Path(__file__).resolve().parents[4]) + "/")
    root = ET.parse(path).getroot()
    # Supported assets are primitive furniture at the world frame, fixed to world.
    for joint in root.findall("joint"):
        if joint.get("type") != "fixed" or joint.find("origin") is not None:
            raise ValueError(f"Unsupported sitting URDF joint transform: {path}")
    return sorted(
        (ET.tostring(c, encoding="unicode").strip() for c in root.findall(".//collision"))
    )


class SittingMotionCommand(MotionCommand):
    """Select an immutable fitted reference; share its SE(2) transform with the stool."""

    def init_buffers(self):
        super().init_buffers()
        entries = self._env.sitting_manifest["entries"]
        self.fixed_motion_ids = torch.tensor([e["reference"] for e in entries], device=self.device)
        self.motion_ids.copy_(self.fixed_motion_ids)
        self._sitting_yaws = torch.tensor([e["yaw"] for e in entries], device=self.device)
        self._sitting_shifts = torch.tensor([e["translation"] for e in entries], device=self.device)
        self._sitting_centers = torch.tensor([e["center"] for e in entries], device=self.device)
        self.trajectory_original_reference_mask.copy_(
            torch.tensor([e["original"] for e in entries], device=self.device)
        )

    def _assign_motion_ids(self, env_ids, *, validating):
        self.motion_ids[env_ids] = self.fixed_motion_ids[env_ids]

    def _sample_trajectory_randomization(self, env_ids, *, force=False):
        # CPU fitting/contact validation already selected complete valid pairs.
        # Resets only choose a time; they must not randomize the fixed furniture again.
        self._set_identity_trajectory_randomization(env_ids)
        self.trajectory_global_rotation_center[env_ids] = self._sitting_centers[env_ids]
        self.trajectory_global_translation[env_ids] = self._sitting_shifts[env_ids]
        self.trajectory_global_rotation_quat[env_ids, 2] = torch.sin(
            self._sitting_yaws[env_ids] / 2
        )
        self.trajectory_global_rotation_quat[env_ids, 3] = torch.cos(
            self._sitting_yaws[env_ids] / 2
        )
        self.trajectory_randomization_initialized[env_ids] = True

    def prepare_new_trajectory_batch(self):
        raise RuntimeError(
            "Sitting geometry is fixed for this run; a new geometry batch requires a new environment"
        )

    def _update_trajectory_visualization(self):
        if getattr(self, "_traj_visualizer", None) is None:
            return
        # Drawing every frame of every source in every env creates millions of
        # RTX instances. Display only the reference belonging to the recorded env.
        env_id = self._env.simulator.video_config.record_env_id
        if not 0 <= env_id < self.num_envs:
            raise ValueError("VIDEO_RECORD_ENV_ID must be smaller than num_envs")
        entry = self._env.sitting_manifest["entries"][env_id]
        ref = entry["reference"]
        start = int(self.motion.motion_start_idx[ref])
        end = int(self.motion.motion_end_idx[ref])
        points = self.motion.body_pos_w[start:end:5, self._trajectory_visualization_body_indices]
        yaw = entry["yaw"]
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = points.new_tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        center = points.new_tensor(entry["center"])
        points = (points - center) @ rotation.T + center + points.new_tensor(entry["translation"])
        points += self._env.simulator.scene.env_origins[env_id]
        self._traj_visualizer.visualize(
            points.reshape(-1, 3),
            marker_indices=torch.tensor([0, 0, 1, 1], device=self.device).repeat(len(points)),
        )
        logger.info("Sitting reference display: env {}, {} markers", env_id, points.numel() // 3)


class WholeBodyTrackingSitting(WholeBodyTrackingManager):
    def __init__(self, tyro_config, *, device):
        term = tyro_config.command.setup_terms["motion_command"]
        motion = term.params["motion_config"]
        if isinstance(motion, dict):
            motion = MotionConfig(**motion)
        paths = [str(Path(p).resolve()) for p in motion.motion_files]
        if not paths:
            raise ValueError("Sitting requires explicit motion-files")
        contacts = list(motion.contact_files)
        if len(contacts) != len(paths):
            raise ValueError("Sitting requires a contact file for every motion")
        contacts = [str(Path(p).resolve()) for p in contacts]
        if tyro_config.training.num_envs < len(paths):
            raise ValueError("num_envs must cover every sitting sequence")
        base_urdf = str(Path(tyro_config.robot.object.object_urdf_path).resolve())
        signature = geometry(base_urdf)
        for p in paths:
            with np.load(p, allow_pickle=False) as data:
                if geometry(str(data["object_urdf_path"].item())) != signature:
                    raise ValueError(
                        f"Different fitted stool for {p}; train that sequence separately"
                    )
        if motion.trajectory_global_translation_range[2] != 0:
            raise ValueError("Sitting global Z translation must be zero to keep feet on ground")
        cfg = tyro_config.simulator.config
        output = Path("logs/sitting_runtime")
        output.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="validated_", dir=output)).resolve()
        request = dict(
            motions=paths,
            contacts=contacts,
            num_envs=tyro_config.training.num_envs,
            seed=tyro_config.training.seed,
            scale_enabled=cfg.randomize_object_scale,
            scale_bounds=[list(cfg.object_scale_range[a]) for a in "xyz"],
            pose_enabled=motion.randomize_trajectory,
            yaw_range=motion.trajectory_global_rotation_range,
            translation_range=motion.trajectory_global_translation_range,
            original_fraction=motion.trajectory_original_reference_fraction,
        )
        if not 0 <= request["original_fraction"] <= 1:
            raise ValueError("Invalid original-reference fraction")
        (run / "request.json").write_text(json.dumps(request, indent=2))
        logger.info("Sitting CPU geometry/contact validation: {}", run)
        # Keep MuJoCo fitting on CPU in the existing retarget environment.
        python = Path.home() / "miniconda3/envs/hsretargeting/bin/python"
        fit_env = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
            fit_env.pop(name, None)
        subprocess.run(
            [str(python), "-m", "ohm.rl.envs.wbt.sitting_fit", str(run / "request.json")],
            check=True,
            env=fit_env,
        )
        self.sitting_manifest = json.loads((run / "manifest.json").read_text())
        references = self.sitting_manifest["references"]
        updated_motion = dataclasses.replace(
            motion,
            motion_file=references[0]["motion"],
            contact_file=references[0]["contact"],
            motion_files=[e["motion"] for e in references],
            contact_files=[e["contact"] for e in references],
            # Geometry was validated above; no duplicate GPU IK caches/independent deformations.
            validate_trajectory=False,
            trajectory_rotation_range=0.0,
            trajectory_translation_range=[0.0, 0.0, 0.0],
            trajectory_root_rotation_range=0.0,
            trajectory_root_translation_range=[0.0, 0.0, 0.0],
            trajectory_ankle_rotation_range=0.0,
            trajectory_ankle_translation_range=[0.0, 0.0, 0.0],
        )
        stages = {}
        for stage in ("setup_terms", "reset_terms", "step_terms"):
            stages[stage] = {
                name: dataclasses.replace(
                    t,
                    func="ohm.rl.envs.wbt.wbt_manager_sitting:SittingMotionCommand",
                    params={
                        **t.params,
                        **(
                            {"motion_config": updated_motion} if "motion_config" in t.params else {}
                        ),
                    },
                )
                if name == "motion_command"
                else t
                for name, t in getattr(tyro_config.command, stage).items()
            }
        sim = dataclasses.replace(
            cfg,
            randomize_object_scale=False,
            sitting_randomization_manifest=str(run / "manifest.json"),
            scene=dataclasses.replace(cfg.scene, replicate_physics=False),
        )
        randomization = tyro_config.randomization
        if randomization is not None:
            randomization = dataclasses.replace(
                randomization,
                setup_terms={
                    k: v
                    for k, v in randomization.setup_terms.items()
                    if k != "scale_object_rigid_body_mass_startup"
                },
            )
        updated = dataclasses.replace(
            tyro_config,
            command=dataclasses.replace(tyro_config.command, **stages),
            simulator=dataclasses.replace(tyro_config.simulator, config=sim),
            randomization=randomization,
        )
        logger.info(
            "Sitting: {} shared references, {} envs; whole-pair replacement only; manifest={}",
            len(references),
            request["num_envs"],
            run / "manifest.json",
        )
        super().__init__(updated, device=device)
