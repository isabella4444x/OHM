from __future__ import annotations

import builtins
import json
import copy
import dataclasses
import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Any

import pathlib
import trimesh

from ohm.rl.config_types.full_sim import FullSimConfig
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
import isaaclab.terrains as terrain_gen
import omni.log
import torch
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import ViewerCfg, mdp
from isaaclab.managers import EventManager, SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg, RayCaster, RayCasterCfg, patterns
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains.utils import create_prim_from_mesh
from isaaclab.utils.timer import Timer
from loguru import logger
from omegaconf import DictConfig

from ohm.rl.utils.module_utils import get_asset_root
from ohm.rl.utils.path import resolve_data_file_path
from ohm.rl.config_types.simulator import SimulatorInitConfig, SceneConfig
from ohm.rl.managers.terrain import TerrainManager
from ohm.rl.simulator.base_simulator.base_simulator import BaseSimulator
from ohm.rl.simulator.isaacsim.event_cfg import EventCfg
from ohm.rl.simulator.isaacsim.events import randomize_body_com, randomize_rigid_body_inertia
from ohm.rl.simulator.isaacsim.isaaclab_viewpoint_camera_controller import ViewportCameraController
from ohm.rl.simulator.isaacsim.isaacsim_articulation_cfg import ARTICULATION_CFG
from ohm.rl.simulator.isaacsim.usd_file_loader import USDFileLoader
from ohm.rl.simulator.isaacsim.registry_utils import register_objects
from ohm.rl.simulator.isaacsim.proxy_utils import AllRootStatesProxy, RootStatesProxy
from ohm.rl.simulator.isaacsim.state_adapter import IsaacSimStateAdapter
from ohm.rl.simulator.isaacsim.prim_utils import (
    log_robot_properties,
    print_prim_tree,
    UsdSceneLoaderCfg,
    create_usd_scene_loader,
)
from ohm.rl.simulator.isaacsim.video_recorder import IsaacSimVideoRecorder
from ohm.rl.simulator.shared.virtual_gantry import (
    VirtualGantry,
    create_virtual_gantry,
    GantryCommand,
    GantryCommandData,
)

from ohm.rl.simulator.types import ActorNames, ActorIndices, EnvIds, ActorStates, ActorPoses


class IsaacSim(BaseSimulator):
    def __init__(self, tyro_config: FullSimConfig, terrain_manager: TerrainManager, device: str):
        super().__init__(tyro_config, terrain_manager, device)

        # Add device attribute for base simulator compatibility
        self.device = device
        self._fatal_physics_error = None

        sim_config: SimulationCfg = SimulationCfg(
            dt=1.0 / self.simulator_config.sim.fps,
            render_interval=self.simulator_config.sim.render_interval,
            device=self.sim_device,
            physx=PhysxCfg(
                bounce_threshold_velocity=self.simulator_config.sim.physx.bounce_threshold_velocity,
                solver_type=self.simulator_config.sim.physx.solver_type,
                max_position_iteration_count=self.simulator_config.sim.physx.num_position_iterations,
                max_velocity_iteration_count=self.simulator_config.sim.physx.num_velocity_iterations,
                gpu_max_rigid_patch_count=10 * 2**15,
            ),
            # Global physics material, can be overridden by the individual articulation
            # Can be inspected by:
            # materials = self._robot.root_physx_view.get_material_properties()
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,  # default is 0.5
                dynamic_friction=1.0,  # default is 0.5
                restitution=0.0,
            ),
        )

        # create a simulation context to control the simulator
        if SimulationContext.instance() is None:
            self.sim: SimulationContext = SimulationContext(sim_config)
        else:
            raise RuntimeError("Simulation context already exists. Cannot create a new one.")

        self.sim.set_camera_view([2.0, 0.0, 2.5], [-0.5, 0.0, 0.5])

        logger.info("IsaacSim initialized.")
        # Log useful information
        logger.info("[INFO]: Base environment:")
        logger.info(f"\tEnvironment device    : {self.sim_device}")
        logger.info(f"\tPhysics step-size     : {1.0 / self.simulator_config.sim.fps}")
        logger.info(
            f"\tRendering step-size   : {1.0 / self.simulator_config.sim.fps * self.simulator_config.sim.substeps}"
        )

        if self.simulator_config.sim.render_interval < self.simulator_config.sim.control_decimation:
            msg = (
                f"The render interval ({self.simulator_config.sim.render_interval}) is smaller than the decimation "
                f"({self.simulator_config.sim.control_decimation}). Multiple render calls will happen for each "
                "environment step. If this is not intended, set the render interval to be equal to the decimation."
            )
            logger.warning(msg)

        scene_config: InteractiveSceneCfg = InteractiveSceneCfg(
            num_envs=self.training_config.num_envs,
            env_spacing=self.simulator_config.scene.env_spacing,
            replicate_physics=self.simulator_config.scene.replicate_physics,
        )
        # generate scene
        with Timer("[INFO]: Time taken for scene creation", "scene_creation"):
            self.scene = InteractiveScene(scene_config)
            self._setup_scene()
        print("[INFO]: Scene manager: ", self.scene)

        if self.simulator_config.viewer.enable_tracking:
            viewer_config: ViewerCfg = ViewerCfg(origin_type="asset_root", asset_name="robot", eye=(0.0, -1.5, 1.5))
        else:
            viewer_config: ViewerCfg = ViewerCfg()

        if self.sim.render_mode >= self.sim.RenderMode.PARTIAL_RENDERING:
            self.viewport_camera_controller: ViewportCameraController | None = ViewportCameraController(
                self, viewer_config
            )
        else:
            self.viewport_camera_controller = None

        # play the simulator to activate physics handles
        # note: this activates the physics simulation view that exposes TensorAPIs
        # note: when started in extension mode, first call sim.reset_async() and then initialize the managers
        if builtins.ISAAC_LAUNCHED_FROM_TERMINAL is False:  # type: ignore[attr-defined]
            logger.info("Starting the simulation. This may take a few seconds. Please wait...")
            with Timer("[INFO]: Time taken for simulation start", "simulation_start"):
                self.sim.reset()

        if self.simulator_config.sitting_randomization_manifest:
            import carb.logging
            def physics_log(source, level, filename, line_number, message):
                if 'physx' in source.lower() and any(s in message.lower() for s in
                    ('failed to allocate memory', 'cuda error', 'scene state is corrupted', 'fail to launch kernel')):
                    self._fatal_physics_error = message
            self._physics_log_callback = physics_log
            self._physics_log_handle = carb.logging.acquire_logging().add_logger(physics_log)


        self.default_coms = self._robot.root_physx_view.get_coms().clone()
        self.base_com_bias = torch.zeros((self.training_config.num_envs, 3), dtype=torch.float, device="cpu")

        self.events_cfg = EventCfg()

        self.event_manager = EventManager(self.events_cfg, self)
        print("[INFO] Event Manager: ", self.event_manager)

        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        # -- event manager used for randomization
        # if self.cfg.events:
        #     self.event_manager = EventManager(self.cfg.events, self)
        #     print("[INFO] Event Manager: ", self.event_manager)

        if "cuda" in self.sim_device:
            torch.cuda.set_device(self.sim_device)

        # # extend UI elements
        # # we need to do this here after all the managers are initialized
        # # this is because they dictate the sensors and commands right now
        # if self.sim.has_gui() and self.cfg.ui_window_class_type is not None:
        #     self._window = self.cfg.ui_window_class_type(self, window_name="IsaacLab")
        # else:
        #     # if no window, then we don't need to store the window
        #     self._window = None

        # perform events at the start of the simulation
        # if self.cfg.events:
        #     if "startup" in self.event_manager.available_modes:
        #         self.event_manager.apply(mode="startup")

        # # -- set the framerate of the gym video recorder wrapper so that the playback speed of
        # the produced video matches the simulation
        # self.metadata["render_fps"] = 1. / self.config.sim.fps * self.config.sim.control_decimation

        self._sim_step_counter = 0

        if self.video_config.enabled:
            self.video_recorder = IsaacSimVideoRecorder(self.video_config, self)

        # debug visualization
        # self.draw = _debug_draw.acquire_debug_draw_interface()

        # print the environment information

        logger.info("Completed setting up the environment...")

    def _setup_scene(self) -> None:
        self._load_scene_config()

        # Contact reporting and the legacy all-body sensor remain enabled for
        # undesired-contact rewards. Only the finer contact-match sensors are optional.
        self.activate_contact_sensors = True
        self.use_contact_match = self.simulator_config.use_contact_match

        robot_asset_cfg = self.robot_config.asset

        asset_root = robot_asset_cfg.asset_root
        if asset_root.startswith("@assets"):
            asset_root = asset_root.replace("@assets", get_asset_root())
        elif asset_root.startswith("@ohm/"):
            asset_root = asset_root.replace("@ohm", get_asset_root())
        elif asset_root.startswith("@holosoma/"):
            asset_root = asset_root.replace("@holosoma", "/home/salty/holosoma/src/holosoma/holosoma")

        robot_rigid_props = sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=robot_asset_cfg.linear_damping,
            angular_damping=robot_asset_cfg.angular_damping,
            max_linear_velocity=robot_asset_cfg.max_linear_velocity,
            max_angular_velocity=robot_asset_cfg.max_angular_velocity,
            max_depenetration_velocity=1.0,
        )

        robot_articulation_props = sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=robot_asset_cfg.enable_self_collisions,
            # NOTE: (4, 0) -> (8, 4) necessary for reproducing FAR-tracking-implementation
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        )

        if robot_asset_cfg.usd_file is None:
            # convert from urdf dynamically
            asset_path = robot_asset_cfg.urdf_file
            full_urdf_path = os.path.abspath(os.path.join(asset_root, asset_path))

            # Reuse local USDs across collection rounds. Isolate concurrent
            # trainers by parent PID and their workers by rank.
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            usd_conversion_dir = os.path.join(
                "/tmp", f"ohm_robot_usd_{os.getppid()}", f"rank{local_rank}"
            )
            logger.info(f"Robot USD conversion cache: {usd_conversion_dir}")

            # Isaac Sim 4.5 does not honor Isaac Gym's dont_collapse URDF tag.
            # Keep fixed links when they are explicitly required by the robot state.
            urdf_root = ET.parse(full_urdf_path).getroot()
            fixed_children = {
                joint.find("child").get("link")
                for joint in urdf_root.findall("joint")
                if joint.get("type") == "fixed" and joint.find("child") is not None
            }
            required_fixed_links = fixed_children.intersection(self.robot_config.body_names)
            merge_fixed_joints = robot_asset_cfg.collapse_fixed_joints and not required_fixed_links
            if required_fixed_links and robot_asset_cfg.collapse_fixed_joints:
                logger.info(f"Preserving required fixed robot links: {sorted(required_fixed_links)}")

            spawn = sim_utils.UrdfFileCfg(
                usd_dir=usd_conversion_dir,
                asset_path=full_urdf_path,
                fix_base=robot_asset_cfg.fix_base_link,
                merge_fixed_joints=merge_fixed_joints,
                replace_cylinders_with_capsules=robot_asset_cfg.replace_cylinder_with_capsule,
                force_usd_conversion=False,
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                        stiffness=0,
                        damping=0,
                    ),
                    target_type="none",
                ),
                activate_contact_sensors=self.activate_contact_sensors,
                rigid_props=robot_rigid_props,
                articulation_props=robot_articulation_props,
            )
        else:
            asset_path = robot_asset_cfg.usd_file
            spawn = sim_utils.UsdFileCfg(
                usd_path=os.path.abspath(os.path.join(asset_root, asset_path)),
                activate_contact_sensors=self.activate_contact_sensors,
                rigid_props=robot_rigid_props,
                articulation_props=robot_articulation_props,
            )

        # prepare to override the articulation configuration in
        # ohm/ohm/simulator/isaacsim_articulation_cfg.py
        default_joint_angles = copy.deepcopy(self.robot_config.init_state.default_joint_angles)
        # import ipdb; ipdb.set_trace()
        init_state = ArticulationCfg.InitialStateCfg(
            pos=tuple(self.robot_config.init_state.pos),
            joint_pos={joint_name: joint_angle for joint_name, joint_angle in default_joint_angles.items()},
            joint_vel={".*": 0.0},
        )

        dof_names_list = copy.deepcopy(self.robot_config.dof_names)
        # for i, name in enumerate(dof_names_list):
        #     dof_names_list[i] = name.replace("_joint", "")
        dof_effort_limit_list = self.robot_config.dof_effort_limit_list
        dof_vel_limit_list = self.robot_config.dof_vel_limit_list
        dof_armature_list = self.robot_config.dof_armature_list
        dof_joint_friction_list = self.robot_config.dof_joint_friction_list

        # get kp and kd from config
        kp_list = []
        kd_list = []
        stiffness_dict = self.robot_config.control.stiffness
        damping_dict = self.robot_config.control.damping

        for i in range(len(dof_names_list)):
            dof_names_i_without_joint = dof_names_list[i].replace("_joint", "")
            for key in stiffness_dict:
                if key in dof_names_i_without_joint:
                    kp_list.append(stiffness_dict[key])
                    kd_list.append(damping_dict[key])
                    print(f"key: {key}, kp: {stiffness_dict[key]}, kd: {damping_dict[key]}")

        # ImplicitActuatorCfg IdealPDActuatorCfg
        actuators = {
            dof_names_list[i]: IdealPDActuatorCfg(
                joint_names_expr=[dof_names_list[i]],
                effort_limit=dof_effort_limit_list[i],
                velocity_limit=dof_vel_limit_list[i],
                # effort_limit_sim=dof_effort_limit_list[i],
                # velocity_limit_sim=dof_vel_limit_list[i],
                stiffness=0,
                damping=0,
                armature=dof_armature_list[i],
                friction=dof_joint_friction_list[i],
            )
            for i in range(len(dof_names_list))
        }

        robot_articulation_config: ArticulationCfg = ARTICULATION_CFG.replace(
            prim_path="/World/envs/env_.*/Robot", spawn=spawn, init_state=init_state, actuators=actuators
        )

        self.contact_part_names = list(self.robot_config.contact_part_names)
        self.contact_link_names = list(self.robot_config.contact_sensor_body_names)
        contact_link_region_mapping = list(self.robot_config.contact_link_region_mapping)
        if self.use_contact_match and not self.contact_link_names:
            if not self.robot_config.asset.robot_type.startswith("g1"):
                raise ValueError(
                    "Old checkpoint has no contact mapping and automatic fallback is only defined for G1"
                )
            from ohm.contact_mapping import CONTACT_PART_NAMES, contact_sensor_body_names

            self.contact_part_names = list(CONTACT_PART_NAMES)
            self.contact_link_names = list(contact_sensor_body_names)
            contact_link_region_mapping = list(range(len(self.contact_link_names)))
            logger.warning("Loaded canonical G1 contact mapping missing from an older checkpoint config")
        self.contact_point_names = self.contact_part_names
        if len(self.contact_link_names) != len(contact_link_region_mapping):
            raise ValueError(
                "contact_sensor_body_names and contact_link_region_mapping must have equal length"
            )
        missing_contact_bodies = set(self.contact_link_names) - set(self.robot_config.body_names)
        if missing_contact_bodies:
            raise ValueError(f"Contact sensor bodies are not robot bodies: {sorted(missing_contact_bodies)}")
        if contact_link_region_mapping and (
            min(contact_link_region_mapping) < 0
            or max(contact_link_region_mapping) >= len(self.contact_part_names)
        ):
            raise ValueError("contact_link_region_mapping contains an invalid contact region index")
        self._contact_link_region_mapping = contact_link_region_mapping
        self.contact_part_body_names = {name: [] for name in self.contact_part_names}
        for body_name, region_index in zip(self.contact_link_names, contact_link_region_mapping):
            self.contact_part_body_names[self.contact_part_names[region_index]].append(body_name)

        self.contact_target_names = []
        self._contact_filter_prim_paths = []
        if self.robot_config.object.object_urdf_path:
            self.contact_target_names.append("object")
            # URDF objects are spawned below an Xform root; PhysX filtering must
            # target the rigid link rather than the non-rigid /Object container.
            if self.robot_config.object.is_terrain:
                object_urdf = resolve_data_file_path(self.robot_config.object.object_urdf_path)
                root = ET.parse(object_urdf).getroot()
                terrain_links = [
                    link.get("name")
                    for link in root.findall("link")
                    if link.get("name") and link.find("collision") is not None
                ]
                if not terrain_links:
                    raise ValueError(f"Terrain URDF has no collidable links: {object_urdf}")
                self._contact_filter_prim_paths.extend(
                    f"/World/envs/env_.*/Object/{link_name}" for link_name in terrain_links
                )
            else:
                self._contact_filter_prim_paths.append("/World/envs/env_.*/Object/.*_link")
        self.contact_target_names.append("terrain")

        global_contact_sensor_config = ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/.*",
            history_length=self.simulator_config.contact_sensor_history_length,
            update_period=0.005,
            track_air_time=True,
            force_threshold=self.simulator_config.contact_sensor_force_threshold,
            debug_vis=False,
        )
        part_contact_sensor_configs = {
            body_name: ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/Robot/{body_name}",
                history_length=1,
                update_period=0.005,
                track_air_time=False,
                # Contact-point tracking is off by default; Isaac Lab 2.1 has no such option.
                force_threshold=self.simulator_config.contact_sensor_force_threshold,
                filter_prim_paths_expr=self._contact_filter_prim_paths,
                debug_vis=False,
            )
            for body_name in self.contact_link_names
        }

        terrain_prim_path = "/World/ground"
        height_scanner_config = None
        terrain_state = self.terrain_manager.get_state("locomotion_terrain")
        if terrain_state.mesh_type not in ["fake", None]:
            # Add a height scanner to the torso to detect the height of the terrain mesh
            # TODO: Scene USD files need ground mapping
            height_scanner_config = RayCasterCfg(
                prim_path=f"/World/envs/env_.*/Robot/{self.robot_config.body_names[0]}",
                offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
                attach_yaw_only=True,
                # Apply a grid pattern that is smaller than the resolution to only return one height value.
                pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.05, 0.05]),
                debug_vis=False,
                mesh_prim_paths=[terrain_prim_path],
            )

        global_collision_prims = []
        if terrain_state.mesh_type == "plane":
            terrain_config = TerrainImporterCfg(
                prim_path=terrain_prim_path,
                terrain_type="plane",
                collision_group=-1,
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                    static_friction=terrain_state.static_friction,
                    dynamic_friction=terrain_state.dynamic_friction,
                    restitution=0.0,
                ),
                debug_vis=False,
            )
            terrain_config.num_envs = self.scene.cfg.num_envs
            terrain_config.env_spacing = self.scene.cfg.env_spacing
            terrain_config.class_type(terrain_config)
            global_collision_prims.append(terrain_config.prim_path)
        elif terrain_state.mesh_type in ["trimesh", "load_obj"]:
            self.terrain = self.terrain_manager.get_state("locomotion_terrain").terrain
            visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0))
            physics_material = sim_utils.RigidBodyMaterialCfg(
                static_friction=terrain_state.static_friction,
                dynamic_friction=terrain_state.dynamic_friction,
                restitution=terrain_state.restitution,
            )

            create_prim_from_mesh(
                terrain_prim_path,
                self.terrain.mesh,
                visual_material=visual_material,
                physics_material=physics_material,
                translation=(0.0, 0.0, 0.0),
            )
            global_collision_prims.append(terrain_prim_path)
            print("[INFO] Successfully created custom terrain mesh")
        else:
            raise ValueError(f"Unsupported terrain mesh type: {terrain_state.mesh_type}")

        self._robot = Articulation(robot_articulation_config)

        print_prim_tree("/World/envs/env_0/Robot")
        log_robot_properties("/World/envs/env_0/Robot", "*")

        self.scene.articulations["robot"] = self._robot

        self.contact_sensor: ContactSensor | None = ContactSensor(global_contact_sensor_config)
        self.part_contact_sensors: dict[str, ContactSensor] = {}
        self.scene.sensors["contact_sensor"] = self.contact_sensor
        if self.use_contact_match:
            for sensor_index, body_name in enumerate(self.contact_link_names):
                sensor = ContactSensor(part_contact_sensor_configs[body_name])
                self.part_contact_sensors[body_name] = sensor
                self.scene.sensors[f"humanoid_contact_{sensor_index}"] = sensor

        if height_scanner_config:
            self._height_scanner = RayCaster(height_scanner_config)
            self.scene.sensors["height_scanner"] = self._height_scanner

        # clone, filter, and replicate
        self.scene.clone_environments(copy_from_source=False)

        if hasattr(self.simulator_config.scene, "usd_file"):
            # Activate collisions with the entire scene
            global_collision_prims.append("/World/scene")

        self.scene.filter_collisions(global_prim_paths=global_collision_prims)

        # add objects if object is provided
        if self.robot_config.object.object_urdf_path:
            # Resolve the object asset urdf path using importlib.resources
            object_asset_urdf_path = resolve_data_file_path(self.robot_config.object.object_urdf_path)
            object_name = "object"  # hardcoded object name
            object_is_terrain = self.robot_config.object.is_terrain
            # IsaacLab's default name uses second-resolution time and seeded
            # random; simultaneous benchmark workers can otherwise collide.
            object_usd_dir = tempfile.mkdtemp(prefix=f"ohm_object_usd_{os.getpid()}_")
            logger.info(f"Object USD conversion directory: {object_usd_dir}")
            if object_is_terrain:
                # HF assets may reference an undeclared world parent. Repair a
                # runtime copy; preserve the source asset and its provenance.
                source_urdf = pathlib.Path(object_asset_urdf_path).resolve()
                terrain_tree = ET.parse(source_urdf)
                terrain_root = terrain_tree.getroot()
                links = {link.get("name") for link in terrain_root.findall("link")}
                parents = {joint.find("parent").get("link") for joint in terrain_root.findall("joint")}
                missing = parents - links
                if missing == {"world"}:
                    terrain_root.insert(0, ET.Element("link", name="world"))
                    for mesh in terrain_root.findall(".//mesh"):
                        filename = mesh.get("filename", "")
                        if filename and not pathlib.Path(filename).is_absolute() and "://" not in filename:
                            mesh.set("filename", str((source_urdf.parent / filename).resolve()))
                    normalized = pathlib.Path(object_usd_dir) / "terrain_with_world.urdf"
                    terrain_tree.write(normalized, encoding="utf-8", xml_declaration=True)
                    object_asset_urdf_path = str(normalized)
                    logger.info("Added missing world link in runtime terrain URDF: {}", normalized)
                elif missing:
                    raise ValueError(f"Undeclared terrain parent links {missing}: {source_urdf}")
            asset_cfg_cls = ArticulationCfg if object_is_terrain else RigidObjectCfg
            object_cfg = asset_cfg_cls(
                prim_path=f"/World/envs/env_.*/Object",
                spawn=sim_utils.UrdfFileCfg(
                    usd_dir=object_usd_dir,
                    fix_base=object_is_terrain,
                    merge_fixed_joints=not object_is_terrain,
                    replace_cylinders_with_capsules=True,
                    asset_path=object_asset_urdf_path,
                    activate_contact_sensors=self.activate_contact_sensors,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=object_is_terrain,
                        retain_accelerations=False,
                        linear_damping=0.01,
                        angular_damping=0.01,
                        max_linear_velocity=1000.0,
                        max_angular_velocity=1000.0,
                        max_depenetration_velocity=1.0,
                    ),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=True,
                        solver_position_iteration_count=8,
                        solver_velocity_iteration_count=4,
                    ),
                    joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
                    ),
                ),
                init_state=asset_cfg_cls.InitialStateCfg(
                    # Movable interaction objects historically start at z=0.5.
                    # Terrain meshes are authored in world coordinates with their
                    # lowest surface at z=0 and must not inherit that offset.
                    pos=(0.0, 0.0, 0.0 if object_is_terrain else 0.5),
                    **({"joint_pos": {}, "joint_vel": {}} if object_is_terrain else {}),
                ),
                **({"actuators": {}} if object_is_terrain else {}),
            )
            if object_is_terrain:
                self._object = Articulation(object_cfg)
                self.scene.articulations[object_name] = self._object
            else:
                self._object = RigidObject(object_cfg)
                self.scene.rigid_objects[object_name] = self._object
            if self.simulator_config.randomize_object_scale:
                if self.simulator_config.scene.replicate_physics:
                    raise ValueError(
                        "Object scale randomization requires "
                        "simulator.config.scene.replicate_physics=False"
                    )
                from isaaclab.envs import mdp

                scale_range = {
                    axis: tuple(self.simulator_config.object_scale_range[axis])
                    for axis in ("x", "y", "z")
                }
                from isaacsim.core.utils.stage import get_current_stage
                from pxr import Gf, Usd, UsdGeom

                stage = get_current_stage()
                object_paths = sim_utils.find_matching_prim_paths(self._object.cfg.prim_path)
                if object_is_terrain:
                    from pxr import UsdPhysics

                    # Preserve the URDF links as separate rigid bodies and give every
                    # terrain element in every environment its own XYZ sample.
                    object_paths = [
                        str(prim.GetPath())
                        for root_path in object_paths
                        for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path))
                        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                        and prim.GetName() != "world"
                    ]
                excluded_paths = []
                if object_is_terrain:
                    excluded_names = set(self.simulator_config.object_scale_excluded_links)
                    excluded_paths = [path for path in object_paths
                                      if stage.GetPrimAtPath(path).GetName() in excluded_names]
                    object_paths = [path for path in object_paths if path not in excluded_paths]
                    logger.info("Terrain scale excluded links: {} ({} bodies)",
                                sorted(excluded_names), len(excluded_paths))
                if not object_paths:
                    raise ValueError("Object scale randomization has no eligible bodies")
                bounds = torch.tensor(
                    [scale_range[axis] for axis in ("x", "y", "z")], dtype=torch.float32
                )
                if not torch.isfinite(bounds).all() or torch.any(bounds[:, 0] <= 0) or torch.any(bounds[:, 1] < bounds[:, 0]):
                    raise ValueError("Object scale bounds must be finite, positive, ordered pairs")
                bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], True, True)
                audit = []
                for path in excluded_paths:
                    box = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
                    audit.append(dict(path=path, excluded=True, factors=[1.0]*3,
                                      before=[list(box.GetMin()), list(box.GetMax())],
                                      after=[list(box.GetMin()), list(box.GetMax())]))
                samples = bounds[:, 0] + torch.rand((len(object_paths), 3)) * (
                    bounds[:, 1] - bounds[:, 0]
                )
                # Clone USDs inherit env_0 opinions. Snapshot every authored value
                # before modifying env_0 so later samples never compound its scale.
                originals = {}
                for path in object_paths:
                    prim = stage.GetPrimAtPath(path)
                    scale_ops = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                                 if op.GetOpType() == UsdGeom.XformOp.TypeScale]
                    originals[path] = (
                        bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange(),
                        bbox_cache.ComputeUntransformedBound(prim).ComputeAlignedRange(),
                        (scale_ops[-1].Get() if scale_ops else None) or Gf.Vec3d(1.0),
                    )
                realized_scales = []
                for path, sample in zip(object_paths, samples.tolist(), strict=True):
                    prim = stage.GetPrimAtPath(path)
                    before, local_box, authored_scale = originals[path]
                    xformable = UsdGeom.Xformable(prim)
                    if object_is_terrain and self.simulator_config.terrain_scale_anchor_bottom:
                        lo, hi = local_box.GetMin(), local_box.GetMax()
                        anchor = [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]]
                        # Transform visual/collision geometry below the rigid link.
                        # Changing the link pose would fight its fixed-joint frames.
                        delta = [anchor[i] * (1-sample[i]) for i in range(3)]
                        transform = Gf.Matrix4d(1.0)
                        transform.SetScale(Gf.Vec3d(*sample))
                        transform.SetTranslateOnly(Gf.Vec3d(*delta))
                        children = [child for child in prim.GetChildren()
                                    if child.GetName() in ("visuals", "collisions")]
                        if not children:
                            raise ValueError(f"Terrain link has no visual/collision containers: {path}")
                        for child in children:
                            geometry = UsdGeom.Xformable(child)
                            transform_op = next((op for op in geometry.GetOrderedXformOps()
                                                 if op.GetOpName() == "xformOp:transform:terrainScale"), None)
                            if transform_op is None:
                                transform_op = geometry.AddTransformOp(opSuffix="terrainScale")
                            transform_op.Set(transform)
                            ops = [op for op in geometry.GetOrderedXformOps() if op != transform_op]
                            geometry.SetXformOpOrder([transform_op, *ops])
                        value = sample
                    else:
                        scale_ops = [op for op in xformable.GetOrderedXformOps()
                                     if op.GetOpType() == UsdGeom.XformOp.TypeScale]
                        scale_op = scale_ops[-1] if scale_ops else xformable.AddScaleOp()
                        value = [float(authored_scale[i]) * sample[i] for i in range(3)]
                        if scale_op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
                            scale_op.Set(Gf.Vec3f(*value))
                        else:
                            scale_op.Set(Gf.Vec3d(*value))
                    bbox_cache.Clear()
                    after = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    audit.append(dict(path=path, excluded=False, factors=sample,
                                      before=[list(before.GetMin()), list(before.GetMax())],
                                      after=[list(after.GetMin()), list(after.GetMax())]))
                    realized_scales.append(value)
                self.object_scale_factors = torch.tensor(
                    realized_scales,
                    dtype=torch.float32,
                    device=self.device,
                )
                self.object_scale_paths = list(object_paths)
                # Re-read after every edit, including excluded slabs, to catch
                # cross-environment inheritance rather than logging assumed values.
                bbox_cache.Clear()
                for row in audit:
                    final_box = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(row["path"])).ComputeAlignedRange()
                    row["after"] = [list(final_box.GetMin()), list(final_box.GetMax())]
                self.object_scale_audit = audit
                audit_path = pathlib.Path(object_usd_dir) / "scale_audit.json"
                audit_path.write_text(json.dumps(audit, indent=2))
                logger.info("Object scale geometry audit: {}", audit_path)
                logger.info(
                    "Applied per-body object/terrain XYZ scales: min={} max={} samples={}",
                    self.object_scale_factors.amin(dim=0).tolist(),
                    self.object_scale_factors.amax(dim=0).tolist(),
                    self.object_scale_factors[: min(4, len(object_paths))].tolist(),
                )

        if self.simulator_config.sitting_randomization_manifest:
            import numpy as np
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import Gf, Usd, UsdGeom

            if self.simulator_config.randomize_object_scale or self.simulator_config.scene.replicate_physics:
                raise ValueError("Paired sitting augmentation requires independent physics and no second object scale")
            manifest_path = pathlib.Path(self.simulator_config.sitting_randomization_manifest)
            entries = json.loads(manifest_path.read_text())["entries"]
            if len(entries) != self.training_config.num_envs:
                raise ValueError("Sitting requires exactly one geometry/reference assignment per environment")
            stage = get_current_stage()
            containers = []
            # Capture authored operations before env_0 changes can be inherited by clones.
            for i in range(self.training_config.num_envs):
                path = f"/World/envs/env_{i}/Object/sit_support"
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    raise ValueError(f"Missing stool rigid link: {path}")
                children = [p for p in prim.GetChildren() if p.GetName() in ("visuals", "collisions")]
                if len(children) != 2:
                    raise ValueError(f"Expected stool visual and collision containers: {path}")
                for child in children:
                    xf = UsdGeom.Xformable(child)
                    containers.append((i, xf, list(xf.GetOrderedXformOps())))
            for i, xf, original_ops in containers:
                matrix = np.asarray(entries[i]["matrix"], dtype=float)
                if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                    raise ValueError("Invalid sitting affine matrix")
                op = next((o for o in xf.GetOrderedXformOps() if o.GetOpName() == "xformOp:transform:sittingBank"), None)
                if op is None:
                    op = xf.AddTransformOp(opSuffix="sittingBank")
                op.Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
                xf.SetXformOpOrder([op, *original_ops])
            # Inspect composed transforms after all edits to detect clone inheritance errors.
            audit = []
            # URDF importer authors already-scaled Cube extent values; BBoxCache
            # scales them a second time. Inspect actual Cube size and transforms.
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            for i, xf, _ in containers:
                actual = np.asarray(xf.GetOrderedXformOps()[0].Get()).T
                expected = np.asarray(entries[i]["matrix"])
                if not np.allclose(actual, expected):
                    raise ValueError(f"Stool/reference pairing mismatch in env {i}")
                if xf.GetPrim().GetName() == "collisions":
                    corners = []
                    for child in Usd.PrimRange(xf.GetPrim(), Usd.TraverseInstanceProxies()):
                        if child.IsA(UsdGeom.Cube):
                            half = UsdGeom.Cube(child).GetSizeAttr().Get() / 2
                            transform = cache.GetLocalToWorldTransform(child)
                            corners.extend(list(transform.Transform(Gf.Vec3d(x, y, z)))
                                           for x in (-half, half) for y in (-half, half) for z in (-half, half))
                    if len(corners) != 40:
                        raise ValueError(f"Expected five stool collision boxes in env {i}")
                    points = np.asarray(corners)
                    audit.append(dict(env_id=i, reference=entries[i]["reference"], matrix=actual.tolist(),
                                      world_bbox=[points.min(axis=0).tolist(), points.max(axis=0).tolist()]))
            audit_path = manifest_path.parent / "simulator_geometry_audit.json"
            audit_path.write_text(json.dumps(audit, indent=2))
            logger.info("Paired sitting geometry: {} environment assignments; audit: {}", len(entries), audit_path)

        # add lights
        # light_config = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.98, 0.95, 0.88))
        # light_config.func("/World/Light", light_config)

        light_config1 = sim_utils.DomeLightCfg(
            intensity=1000.0,
            color=(0.98, 0.95, 0.88),
        )
        light_config1.func("/World/DomeLight", light_config1, translation=(1, 0, 10))

    def _get_base_body_name(self, preference_order: list[str]) -> str:
        """Get the base body name with fallback logic.

        Args:
            preference_order: List of body names to try in order

        Returns:
            The first body name found in the robot's body list

        Raises:
            ValueError: If none of the preferred body names are found
        """
        _, body_names = self._robot.find_bodies(self.robot_config.body_names, preserve_order=True)

        for preferred_name in preference_order:
            if preferred_name in body_names:
                return preferred_name

        raise ValueError(
            f"None of the preferred base body names {preference_order} found in robot body names: {body_names}"
        )

    def get_supported_scene_formats(self) -> list[str]:
        """See base class.

        IsaacSim-specific notes:
        - Supports USD only currently

        Returns
        -------
        List[str]
            ["usd" ]
        """
        return ["usd"]

    def set_headless(self, headless):
        # call super
        super().set_headless(headless)
        if not self.headless:
            from isaacsim.util.debug_draw import _debug_draw

            self.draw = _debug_draw.acquire_debug_draw_interface()
        else:
            self.draw = None

    def _load_scene_config(self) -> None:
        """Load scene configuration with proper separation of concerns.

        Handles both scene files (collections) and individual rigid objects.
        Replaces the previous _load_scene_usd method with a more flexible approach
        that supports multiple scene file formats and individual object loading.
        """
        if self.simulator_config.scene is None:
            return

        scene_config = self.simulator_config.scene

        # Load scene files (USD/URDF scene files as collections) - NEW APPROACH
        if scene_config.scene_files is not None:
            self._load_scene_files(scene_config)

        # Load individual rigid objects
        if scene_config.rigid_objects is not None:
            self._load_rigid_objects(scene_config)

    def _load_scene_files(self, scene_config: SceneConfig) -> None:
        """Load scene files (USD/URDF scene files as collections).

        Loads scene files as collections using the USDFileLoader. This is the new
        approach that replaces direct USD file loading with a more flexible system
        that supports multiple scene file formats.

        Parameters
        ----------
        scene_config : SceneConfig
            Scene configuration containing scene files and asset root path

        Raises
        ------
        ValueError
            If scene_files is an empty list
        """
        if not scene_config.scene_files:  # Empty list
            raise ValueError("scene.scene_files is empty list - remove field or provide scene files")

        usd_loader = USDFileLoader(self.sim, self.scene, self.sim_device)
        scene_collection = usd_loader.load_scene_files(scene_config.scene_files, scene_config.asset_root)

        if scene_collection is not None:
            self.scene.rigid_objects["usd_scene_objects"] = scene_collection

    def _load_rigid_objects(self, scene_config: SceneConfig) -> None:
        """Load individual rigid objects from configuration.

        Loads individual rigid objects using the USDFileLoader and adds them
        to the scene using their configuration names as keys.

        Parameters
        ----------
        scene_config : SceneConfig
            Scene configuration containing rigid objects and asset root path

        Raises
        ------
        ValueError
            If rigid_objects is an empty list
        """
        if not scene_config.rigid_objects:  # Empty list
            raise ValueError("scene.rigid_objects is empty list - remove field or provide objects")

        usd_loader = USDFileLoader(self.sim, self.scene, self.sim_device)
        individual_objects = usd_loader.load_rigid_objects(scene_config.rigid_objects, scene_config.asset_root)

        # Add individual objects to scene using direct config names
        for obj_name, rigid_object in individual_objects.items():
            self.scene.rigid_objects[obj_name] = rigid_object

    def setup(self):
        self.sim_dt = 1.0 / self.simulator_config.sim.fps

    def setup_terrain(self):
        pass

    def load_assets(self):
        """
        save self.num_dofs, self.num_bodies, self.dof_names, self.body_names in simulator class
        """

        dof_names_list = copy.deepcopy(self.robot_config.dof_names)
        # for i, name in enumerate(dof_names_list):
        #     dof_names_list[i] = name.replace("_joint", "")
        # isaacsim only support matching joint names without "joint" postfix

        # init_state=ArticulationCfg.InitialStateCfg(
        #     pos=(0.0, 0.0, 1.05),
        #     joint_pos={
        #         ".*_hip_yaw": 0.0,
        #         ".*_hip_roll": 0.0,
        #         ".*_hip_pitch": -0.28,  # -16 degrees
        #         ".*_knee": 0.79,  # 45 degrees
        #         ".*_ankle": -0.52,  # -30 degrees
        #         "torso": 0.0,
        #         ".*_shoulder_pitch": 0.28,
        #         ".*_shoulder_roll": 0.0,
        #         ".*_shoulder_yaw": 0.0,
        #         ".*_elbow": 0.52,
        #     },
        #     joint_vel={".*": 0.0},
        # ),

        # spawn=sim_utils.UsdFileCfg(
        #     usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1.usd",
        #     activate_contact_sensors=True,
        #     rigid_props=sim_utils.RigidBodyPropertiesCfg(
        #         disable_gravity=False,
        #         retain_accelerations=False,
        #         linear_damping=0.0,
        #         angular_damping=0.0,
        #         max_linear_velocity=1000.0,
        #         max_angular_velocity=1000.0,
        #         max_depenetration_velocity=1.0,
        #     ),
        #     articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        #         enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        #     ),
        # ),

        self.dof_ids, self.dof_names = self._robot.find_joints(dof_names_list, preserve_order=True)
        self.body_ids, self.body_names = self._robot.find_bodies(self.robot_config.body_names, preserve_order=True)

        self._body_list = self.body_names.copy()
        # dof_ids and body_ids is convert dfs order (isaacsim) to dfs order (isaacgym, ohm config)
        # i.e., bfs_order_tensor = dfs_order_tensor[dof_ids]

        # add joint names with "joint" postfix
        # for i, name in enumerate(self.dof_names):
        #     self.dof_names[i] = name + "_joint"
        """
        ipdb> self._robot.find_bodies(robot_config.body_names, preserve_order=True)
        ([0, 1, 4, 8, 12, 16, 2, 5, 9, 13, 17, 3, 6, 10, 14, 18, 7, 11, 15, 19],
        ['pelvis', 'left_hip_yaw_link', 'left_hip_roll_link', 'left_hip_pitch_link', 'left_knee_link',
        'left_ankle_link', 'right_hip_yaw_link', 'right_hip_roll_link', 'right_hip_pitch_link',
        'right_knee_link', 'right_ankle_link', 'torso_link', 'left_shoulder_pitch_link',
        'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 'right_shoulder_pitch_link',
        'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link'])
        ipdb> self._robot.find_bodies(robot_config.body_names, preserve_order=False)
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        ['pelvis', 'left_hip_yaw_link', 'right_hip_yaw_link', 'torso_link', 'left_hip_roll_link',
        'right_hip_roll_link', 'left_shoulder_pitch_link', 'right_shoulder_pitch_link', 'left_hip_pitch_link',
        'right_hip_pitch_link', 'left_shoulder_roll_link', 'right_shoulder_roll_link', 'left_knee_link',
        'right_knee_link', 'left_shoulder_yaw_link', 'right_shoulder_yaw_link', 'left_ankle_link',
        'right_ankle_link', 'left_elbow_link', 'right_elbow_link'])
        """

        self.num_dof = len(self.dof_ids)
        self.num_bodies = len(self.body_ids)

        # warning if the dof_ids order does not match the joint_names order in robot_config
        if self.dof_ids != list(range(self.num_dof)):
            logger.warning(
                "The order of the joint_names in the robot_config does not match the "
                "order of the joint_ids in IsaacSim."
            )

        # assert if  aligns with config
        assert self.num_dof == len(self.robot_config.dof_names), "Number of DOFs must be equal to number of actions"
        assert self.num_bodies == len(self.robot_config.body_names), (
            "Number of bodies must be equal to number of body names"
        )
        # import ipdb; ipdb.set_trace()
        assert self.dof_names == self.robot_config.dof_names, "DOF names must match the config"
        assert self.body_names == self.robot_config.body_names, "Body names must match the config"

        assert self.contact_sensor is not None
        self._contact_to_robot_body_ids = torch.tensor(
            [self.contact_sensor.body_names.index(body_name) for body_name in self.body_names],
            device=self.sim_device,
        )

        self._contact_link_to_part_ids = torch.tensor(
            self._contact_link_region_mapping,
            dtype=torch.long,
            device=self.sim_device,
        )
        per_target_thresholds = getattr(
            self.simulator_config, "contact_sensor_force_thresholds", {}
        )
        self._contact_target_force_thresholds = torch.tensor(
            [
                per_target_thresholds.get(
                    target_name,
                    self.simulator_config.contact_sensor_force_threshold,
                )
                for target_name in self.contact_target_names
            ],
            dtype=torch.float32,
            device=self.sim_device,
        ).view(1, 1, -1)

        # return self.num_dof, self.num_bodies, self.dof_names, self.body_names

    def create_envs(self, num_envs, env_origins, base_init_state):
        self.num_envs = num_envs
        self.base_init_state = base_init_state
        if self.scene.env_origins.shape != env_origins.shape:
            raise ValueError(
                f"Terrain env origins shape {env_origins.shape} does not match "
                f"IsaacSim scene env origins shape {self.scene.env_origins.shape}."
            )
        terrain_state = self.terrain_manager.get_state("locomotion_terrain")
        mesh_type = getattr(terrain_state, "mesh_type", None)
        if mesh_type in {"plane", "fake", "none", None}:
            # For flat/no terrain, IsaacLab already cloned env prims with env_spacing.
            # Replacing those origins with terrain tile samples makes many envs share
            # the same world origin once num_envs exceeds the terrain tile count.
            target_env_origins = self.scene.env_origins.clone()
            logger.info(
                "Using IsaacLab env_spacing origins for flat terrain "
                f"(env_spacing={self.scene.cfg.env_spacing}, num_envs={num_envs})."
            )
        else:
            target_env_origins = env_origins.to(
                device=self.scene.env_origins.device, dtype=self.scene.env_origins.dtype
            )
            xy_span = target_env_origins[:, :2].amax(dim=0) - target_env_origins[:, :2].amin(dim=0)
            if num_envs > 1 and torch.all(xy_span < 1.0e-6):
                logger.warning(
                    "Terrain env origins collapsed in XY for multiple envs; using IsaacLab env_spacing grid."
                )
                target_env_origins = self.scene.env_origins.clone()
                target_env_origins[:, 2] += env_origins[:, 2].to(
                    device=target_env_origins.device, dtype=target_env_origins.dtype
                )
        self.scene.env_origins[:] = target_env_origins
        self.env_origins = self.scene.env_origins
        unique_xy = torch.unique(self.scene.env_origins[:, :2], dim=0).shape[0]
        logger.info(f"Environment origin XY unique count: {unique_xy}/{num_envs}")

        return self.scene, self._robot

    def get_dof_limits_properties(self):
        self.hard_dof_pos_limits = torch.zeros(
            self.num_dof, 2, dtype=torch.float, device=self.sim_device, requires_grad=False
        )
        self.dof_pos_limits = torch.zeros(
            self.num_dof, 2, dtype=torch.float, device=self.sim_device, requires_grad=False
        )
        self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.sim_device, requires_grad=False)
        self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.sim_device, requires_grad=False)
        for i in range(self.num_dof):
            self.hard_dof_pos_limits[i, 0] = self.robot_config.dof_pos_lower_limit_list[i]
            self.hard_dof_pos_limits[i, 1] = self.robot_config.dof_pos_upper_limit_list[i]
            self.dof_pos_limits[i, 0] = self.robot_config.dof_pos_lower_limit_list[i]
            self.dof_pos_limits[i, 1] = self.robot_config.dof_pos_upper_limit_list[i]
            self.dof_vel_limits[i] = self.robot_config.dof_vel_limit_list[i]
            self.torque_limits[i] = self.robot_config.dof_effort_limit_list[i]
            # soft limits
            m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
            r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
            self.dof_pos_limits[i, 0] = m - 0.5 * r * self.robot_config.soft_dof_pos_limit
            self.dof_pos_limits[i, 1] = m + 0.5 * r * self.robot_config.soft_dof_pos_limit
        return self.dof_pos_limits, self.dof_vel_limits, self.torque_limits

    def find_rigid_body_indice(self, body_name):
        """
        ipdb> self.simulator._robot.find_bodies("left_ankle_link")
        ([16], ['left_ankle_link'])
        ipdb> self.simulator.contact_sensor.find_bodies("left_ankle_link")
        ([4], ['left_ankle_link'])

        this function returns the indice of the body in BFS order
        """
        indices, names = self._robot.find_bodies(body_name)
        indices = [self.body_ids.index(i) for i in indices]
        if len(indices) == 0:
            logger.warning(f"Body {body_name} not found in the contact sensor.")
            return None
        if len(indices) == 1:
            return indices[0]
        # multiple bodies found
        logger.warning(f"Multiple bodies found for {body_name}.")
        return indices

    def prepare_sim(self):
        # Wait until play so rigid object collections are initialized
        register_objects(self)

        # Create before state adapter, needs a reference
        self.robot_root_states = RootStatesProxy(self._robot.data.root_state_w)  # (num_envs, 13)

        # Create state adapter after object registry and robot root states are set
        self._state_adapter = IsaacSimStateAdapter(
            device=self.device,
            object_registry=self.object_registry,
            scene=self.scene,
            robot=self._robot,
            robot_states=self.robot_root_states,
        )

        # Create unified access proxy using the state adapter
        self.all_root_states = AllRootStatesProxy(self._state_adapter)

        self.contact_forces_history = torch.zeros(
            self.num_envs, self.simulator_config.contact_sensor_history_length, self.num_bodies, 3, device=self.device
        )
        self.contact_forces = torch.zeros(self.num_envs, self.num_bodies, 3, device=self.device)
        self.contact_link_force_matrix_w = torch.zeros(
            self.num_envs,
            len(self.contact_link_names),
            len(self.contact_target_names),
            3,
            device=self.device,
        )
        self.contact_link_force_magnitude = torch.zeros(
            self.num_envs,
            len(self.contact_link_names),
            len(self.contact_target_names),
            device=self.device,
        )
        self.contact_point_force_matrix_w = torch.zeros(
            self.num_envs,
            len(self.contact_point_names),
            len(self.contact_target_names),
            3,
            device=self.device,
        )
        self.contact_point_force_magnitude = torch.zeros(
            self.num_envs,
            len(self.contact_point_names),
            len(self.contact_target_names),
            device=self.device,
        )
        self.contact_point = torch.zeros(
            self.num_envs,
            len(self.contact_point_names),
            len(self.contact_target_names),
            dtype=torch.bool,
            device=self.device,
        )
        self.contact_part_force_matrix_w = torch.zeros(
            self.num_envs,
            len(self.contact_part_names),
            len(self.contact_target_names),
            3,
            device=self.device,
        )
        self.contact_part_force_magnitude = torch.zeros(
            self.num_envs,
            len(self.contact_part_names),
            len(self.contact_target_names),
            device=self.device,
        )
        self.contact_part = torch.zeros(
            self.num_envs,
            len(self.contact_part_names),
            len(self.contact_target_names),
            dtype=torch.bool,
            device=self.device,
        )

        # Initialize virtual gantry system after object registry setup
        # Initialize virtual gantry using config
        gantry_cfg = self.simulator_config.virtual_gantry
        self.virtual_gantry = create_virtual_gantry(
            sim=self,
            enable=gantry_cfg.enabled,
            attachment_body_names=gantry_cfg.attachment_body_names,
            cfg=gantry_cfg,
        )

        # Initialize bridge system using base class helper
        self._init_bridge()

        # Setup video recording after scene is ready
        if self.video_recorder:
            self.video_recorder.setup_recording()

        # Initialize robot tensors
        self.refresh_sim_tensors()

        # Initialize acceleration tensors ONLY if bridge is enabled
        if self.simulator_config.bridge.enabled:
            logger.info("Bridge enabled: initializing acceleration computation tensors")
            self.dof_acc = torch.zeros(self.num_envs, self.num_dof, device=self.device)
            self.prev_dof_vel = torch.zeros(self.num_envs, self.num_dof, device=self.device)
            self.base_linear_acc = torch.zeros(self.num_envs, 3, device=self.device)
            self.prev_base_lin_vel = torch.zeros(self.num_envs, 3, device=self.device)
        else:
            logger.debug("Bridge disabled: skipping acceleration computation tensors")

    @property
    def dof_state(self):
        # This will always use the latest dof_pos and dof_vel
        return torch.cat([self.dof_pos[..., None], self.dof_vel[..., None]], dim=-1)

    def refresh_sim_tensors(self):
        # Apply reset to recache new wyxz -> xyzw tensor
        self.robot_root_states.reset(self._robot.data.root_state_w)  # (num_envs, 13)

        self.base_quat = self.robot_root_states[:, 3:7]  # (num_envs, 4), xyzw
        self.dof_pos = self._robot.data.joint_pos[:, self.dof_ids]  # (num_envs, num_dof)
        self.dof_vel = self._robot.data.joint_vel[:, self.dof_ids]

        assert self.contact_sensor is not None
        # The body ordering of contact_sensor is different from the body ordering of the robot.
        self.contact_forces[:] = self.contact_sensor.data.net_forces_w[
            :, self._contact_to_robot_body_ids
        ]

        # data.net_forces_w_history is not cleared after reset; only copy recent control steps.
        control_decimation = self.simulator_config.sim.control_decimation
        effective_history_length = min(control_decimation, self.simulator_config.contact_sensor_history_length)
        self.contact_forces_history[:, :effective_history_length] = (
            self.contact_sensor.data.net_forces_w_history[
                :, :effective_history_length, self._contact_to_robot_body_ids
            ]
        )

        if self.use_contact_match:
            link_net_forces = torch.cat(
                [self.part_contact_sensors[name].data.net_forces_w for name in self.contact_link_names],
                dim=1,
            )
            if "object" in self.contact_target_names:
                object_forces = torch.cat(
                    [
                        self.part_contact_sensors[name].data.force_matrix_w
                        for name in self.contact_link_names
                    ],
                    dim=1,
                )
                # A terrain object can contain several rigid links. They are one
                # semantic contact target, so add their force vectors together.
                if object_forces.shape[2] != 1:
                    object_forces = object_forces.sum(dim=2, keepdim=True)
                if self.robot_config.object.is_terrain:
                    # Climbing reference annotations classify both fixed boxes
                    # and the global ground as terrain, never as movable objects.
                    terrain_forces = link_net_forces.unsqueeze(2)
                    object_forces = torch.zeros_like(object_forces)
                else:
                    terrain_forces = link_net_forces.unsqueeze(2) - object_forces
                link_forces = torch.cat([object_forces, terrain_forces], dim=2)
            else:
                link_forces = link_net_forces.unsqueeze(2)
            self.contact_link_force_matrix_w[:] = link_forces
            self.contact_link_force_magnitude[:] = torch.norm(link_forces, dim=-1)
            self.contact_part_force_matrix_w.zero_()
            self.contact_part_force_matrix_w.index_add_(
                1,
                self._contact_link_to_part_ids,
                self.contact_link_force_matrix_w,
            )
            self.contact_part_force_magnitude.zero_()
            for part_index in range(len(self.contact_part_names)):
                link_mask = self._contact_link_to_part_ids == part_index
                if torch.any(link_mask):
                    self.contact_part_force_magnitude[:, part_index] = (
                        self.contact_link_force_magnitude[:, link_mask].amax(dim=1)
                    )
            self.contact_part[:] = (
                self.contact_part_force_magnitude
                > self._contact_target_force_thresholds
            )
            self.contact_point_force_matrix_w[:] = self.contact_part_force_matrix_w
            self.contact_point_force_magnitude[:] = self.contact_part_force_magnitude
            self.contact_point[:] = self.contact_part
        else:
            self.contact_link_force_matrix_w.zero_()
            self.contact_link_force_magnitude.zero_()
            self.contact_point_force_matrix_w.zero_()
            self.contact_point_force_magnitude.zero_()
            self.contact_point.zero_()
            self.contact_part_force_matrix_w.zero_()
            self.contact_part_force_magnitude.zero_()
            self.contact_part.zero_()

        self._rigid_body_pos = self._robot.data.body_pos_w[:, self.body_ids, :]
        self._rigid_body_rot = self._robot.data.body_quat_w[:, self.body_ids][
            :, :, [1, 2, 3, 0]
        ]  # (num_envs, 4) 3 isaacsim use wxyz, we keep xyzw for consistency
        self._rigid_body_vel = self._robot.data.body_lin_vel_w[:, self.body_ids, :]
        self._rigid_body_ang_vel = self._robot.data.body_ang_vel_w[:, self.body_ids, :]

    def clear_contact_forces_history(self, env_id):
        if len(env_id) > 0:
            self.contact_forces_history[env_id, :, :, :] = 0.0

    def apply_torques_at_dof(self, torques):
        self._robot.set_joint_effort_target(torques, joint_ids=self.dof_ids)

    def draw_debug_viz(self):
        if self.virtual_gantry:
            self.virtual_gantry.draw_debug()

    def simulate_at_each_physics_step(self):
        self._check_sitting_physics_health()
        self._sim_step_counter += 1
        # Only render if actively recording (not just if video recorder exists)
        has_video_recording = self.video_recorder is not None and self.video_recorder.is_recording
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors() or has_video_recording

        # Apply virtual gantry forces before physics step
        if self.virtual_gantry:
            self.virtual_gantry.step()

        # Step bridge for updated torques before physics step using base class helper
        self._step_bridge()

        self.scene.write_data_to_sim()

        # simulate
        self.sim.step(render=False)
        self._check_sitting_physics_health()

        # Render between steps only IF the GUI or sensor need it
        # note: we assume the render interval to be the shortest accepted rendering interval.
        #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
        if self._sim_step_counter % self.simulator_config.sim.render_interval == 0 and is_rendering:
            self.render()

        # update buffers at sim
        self.scene.update(dt=1.0 / self.simulator_config.sim.fps)

        # Need to update these tensors after each step, since they are used in `_apply_force_in_physics_step`
        self.dof_pos = self._robot.data.joint_pos[:, self.dof_ids]  # (num_envs, num_dof)
        self.dof_vel = self._robot.data.joint_vel[:, self.dof_ids]

        # Update accelerations ONLY if bridge is enabled
        if self.simulator_config.bridge.enabled:
            # Update DOF acceleration using numerical differentiation
            self.dof_acc = (self.dof_vel - self.prev_dof_vel) / self.sim_dt
            self.prev_dof_vel = self.dof_vel.clone()

            # Update base linear acceleration using numerical differentiation
            current_base_vel = self.robot_root_states[:, 7:10]
            self.base_linear_acc = (current_base_vel - self.prev_base_lin_vel) / self.sim_dt
            self.prev_base_lin_vel = current_base_vel.clone()

        # Call video recorder capture frame if recording is active
        if self.video_recorder:
            self.capture_video_frame(self.video_config.record_env_id)

    def _check_sitting_physics_health(self):
        if self._fatal_physics_error:
            raise RuntimeError('PhysX failed; stop before corrupt transitions/checkpoints: ' + self._fatal_physics_error)
        if self.simulator_config.sitting_randomization_manifest and self._sim_step_counter % 200 == 0:
            free, total = torch.cuda.mem_get_info(self.device)
            if free < 1024**3:
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(self.device)
                if free < 1024**3:
                    raise RuntimeError(f'Insufficient GPU headroom for PhysX: {free/1024**3:.2f}/{total/1024**3:.2f} GiB free; reduce num_envs')

    def setup_viewer(self):
        self.viewer = self.viewport_camera_controller

        # Initialize commands tensor if not already done
        if not hasattr(self, "commands"):
            self.commands = torch.zeros((self.training_config.num_envs, 12), device=self.sim_device)

        # Set up keyboard handling
        if self.viewport_camera_controller is not None:
            self._setup_keyboard_controls()

    def _setup_keyboard_controls(self):
        """Set up keyboard controls for the simulator."""
        try:
            # Import necessary modules
            import carb.input
            import omni.appwindow

            # Get the input interface
            self.input_interface = carb.input.acquire_input_interface()
            self.appwindow = omni.appwindow.get_default_app_window()
            self.keyboard = self.appwindow.get_keyboard()

            # Define key mappings
            self.key_commands = {
                "W": "forward_command",
                "S": "backward_command",
                "A": "left_command",
                "D": "right_command",
                "Q": "heading_left_command",
                "E": "heading_right_command",
                "Z": "zero_command",
                "X": "walk_stand_toggle",
                "U": "height_up",
                "L": "height_down",
                "I": "waist_yaw_up",
                "K": "waist_yaw_down",
                "P": "push_robots",
                "Y": "toggle_camera_tracking",
                # Virtual gantry controls (using enum)
                "KEY_7": GantryCommand.LENGTH_ADJUST,  # decrease
                "KEY_8": GantryCommand.LENGTH_ADJUST,  # increase
                "KEY_9": GantryCommand.TOGGLE,
                "KEY_0": GantryCommand.FORCE_ADJUST,
                "MINUS": GantryCommand.FORCE_SIGN_TOGGLE,
            }

            # Initialize push_requested flag
            self.push_requested = False

            # Register keyboard callback
            def keyboard_callback(event, *args, **kwargs):
                # Only process key press events
                if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                    if event.input.name in self.key_commands:
                        command = self.key_commands[event.input.name]
                        if command == "forward_command":
                            self.commands[:, 0] += 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "backward_command":
                            self.commands[:, 0] -= 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "left_command":
                            self.commands[:, 1] -= 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "right_command":
                            self.commands[:, 1] += 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "heading_left_command":
                            self.commands[:, 3] -= 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "heading_right_command":
                            self.commands[:, 3] += 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "zero_command":
                            self.commands[:, :4] = 0
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "walk_stand_toggle":
                            self.commands[:, 4] = 1 - self.commands[:, 4]
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "height_up":
                            self.commands[:, 8] += 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "height_down":
                            self.commands[:, 8] -= 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "waist_yaw_up":
                            self.commands[:, 5] += 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "waist_yaw_down":
                            self.commands[:, 5] -= 0.1
                            logger.info(f"Current Command: {self.commands[:,]}")
                        elif command == "push_robots":
                            logger.info("Push Robots Requested")
                            self.push_requested = True
                        elif command == "toggle_camera_tracking":
                            was_enabled = self.simulator_config.viewer.enable_tracking
                            self.simulator_config = dataclasses.replace(
                                self.simulator_config,
                                viewer=dataclasses.replace(
                                    self.simulator_config.viewer, enable_tracking=not was_enabled
                                ),
                            )

                            if self.viewport_camera_controller is not None:
                                if self.simulator_config.viewer.enable_tracking and not was_enabled:
                                    # ENABLING tracking: capture current camera offset first
                                    self.viewport_camera_controller.capture_current_camera_offset()
                                    self.viewport_camera_controller.update_view_to_asset_root("robot")
                                elif not self.simulator_config.viewer.enable_tracking:
                                    # DISABLING tracking: freeze camera at current position
                                    # The callback only runs when origin_type == "asset_root", so setting it to
                                    # anything else will stop tracking while keeping the camera at its current position
                                    self.viewport_camera_controller.cfg.origin_type = "static"

                            status = "ON" if self.simulator_config.viewer.enable_tracking else "OFF"
                            logger.info(f"Camera tracking: {status}")
                        # Virtual gantry commands (using enum)
                        elif command == GantryCommand.LENGTH_ADJUST:
                            if self.virtual_gantry:
                                # Differentiate between KEY_7 (decrease) and KEY_8 (increase)
                                amount = -0.1 if event.input.name == "KEY_7" else 0.1
                                command_data = GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": amount})
                                self.virtual_gantry.handle_command(command_data)
                        elif command == GantryCommand.TOGGLE:
                            if self.virtual_gantry:
                                command_data = GantryCommandData(GantryCommand.TOGGLE)
                                self.virtual_gantry.handle_command(command_data)
                        elif command == GantryCommand.FORCE_ADJUST:
                            if self.virtual_gantry:
                                command_data = GantryCommandData(GantryCommand.FORCE_ADJUST)
                                self.virtual_gantry.handle_command(command_data)
                        elif command == GantryCommand.FORCE_SIGN_TOGGLE:
                            if self.virtual_gantry:
                                command_data = GantryCommandData(GantryCommand.FORCE_SIGN_TOGGLE)
                                self.virtual_gantry.handle_command(command_data)
                        return True
                return False

            self.keyboard_sub = self.input_interface.subscribe_to_keyboard_events(
                self.keyboard,
                lambda event, *args: keyboard_callback(event, *args),
            )
            logger.info("Keyboard controls initialized")

        except Exception as e:
            logger.warning(f"Could not initialize keyboard controls: {e}")

    def render(self, sync_frame_time=True):
        self.sim.render()
        if self.debug_viz_enabled:
            self.clear_lines()
            self.draw_debug_viz()

    # debug visualization - delegate to draw adapter
    def clear_lines(self):
        """Delegate to draw adapter."""
        from ohm.rl.utils.draw import clear_lines

        clear_lines(self)

    def draw_sphere(self, pos, radius, color, env_id, pos_id):
        """Delegate to draw adapter."""
        from ohm.rl.utils.draw import draw_sphere

        draw_sphere(self, pos, radius, color, env_id, pos_id)

    def draw_line(self, start_point, end_point, color, env_id):
        """Delegate to draw adapter."""
        from ohm.rl.utils.draw import draw_line

        draw_line(self, start_point, end_point, color, env_id)

    def set_actor_root_state_tensor_robots(self, env_ids=None, root_states=None):
        """See base class.

        IsaacSim-specific notes:
        - Quaternions converted from (x,y,z,w) to (w,x,y,z) format for IsaacSim compatibility
        """
        if env_ids is None:
            env_ids = torch.arange(getattr(self, "num_envs", self.training_config.num_envs), device=self.sim_device)

        if root_states is None:
            robot_root_states = self.robot_root_states
        elif isinstance(root_states, AllRootStatesProxy):
            robot_root_states = self.robot_root_states
        elif isinstance(root_states, RootStatesProxy):
            # assumes the user passed in robot_root_states directly
            robot_root_states = root_states
        else:
            raise ValueError(f"Unexpected root states type: {type(root_states)}")

        self._robot.write_root_pose_to_sim(robot_root_states._get_wxyz(env_ids)[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(robot_root_states._get_wxyz(env_ids)[:, 7:], env_ids)

    def set_dof_state_tensor_robots(self, env_ids=None, dof_states=None):
        """See base class.

        IsaacSim-specific notes:
        - Tensor format: 3D [num_envs, num_dofs, 2] (differs from IsaacGym's flattened format)

        Examples
        --------
        >>> # IsaacSim format: 3D [num_envs, num_dofs, 2]
        >>> env_ids = torch.tensor([0, 1], device=device)
        >>> dof_states = torch.zeros(len(env_ids), sim.num_dof, 2, device=device)
        >>> dof_states[:, :, 0] = default_joint_positions  # 2D positions [envs, dofs]
        >>> dof_states[:, :, 1] = 0.0  # Zero velocities
        >>> sim.set_dof_state_tensor_robots(env_ids, dof_states)
        """
        if env_ids is None:
            env_ids = torch.arange(getattr(self, "num_envs", self.training_config.num_envs), device=self.sim_device)

        if dof_states is None:
            dof_states = self.dof_state

        dof_pos, dof_vel = dof_states[env_ids, :, 0], dof_states[env_ids, :, 1]
        self._robot.write_joint_state_to_sim(dof_pos, dof_vel, self.dof_ids, env_ids)

    def get_actor_indices(self, names: str | ActorNames, env_ids: EnvIds | None = None) -> ActorIndices:
        """See base class."""
        return self.object_registry.get_object_indices(names, env_ids)

    def get_actor_states(self, names: ActorNames, env_ids: EnvIds) -> ActorStates:
        """Read actor states through the same registry/proxy path used by the setter."""
        actor_indices = self.get_actor_indices(names, env_ids)
        return self.all_root_states[actor_indices, :13]

    def set_actor_states(self, names: ActorNames, env_ids: EnvIds, states: ActorStates):
        """See base class.

        IsaacSim-specific notes:
        - Uses AllRootStatesProxy for unified tensor access
        - Automatically calls write_state_updates() for immediate sync
        """
        actor_indices = self.get_actor_indices(names, env_ids)
        self.all_root_states[actor_indices, :13] = states
        self.write_state_updates()

    def get_actor_initial_poses(self, names: ActorNames, env_ids: EnvIds | None = None) -> ActorPoses:
        """See base class."""
        if not names:
            return torch.empty(0, 7, device=self.sim_device, dtype=torch.float32)

        # Determine which environments to use
        if env_ids is None:
            num_envs = getattr(self, "num_envs", self.scene.num_envs)
            env_ids = torch.arange(num_envs, device=self.sim_device)

        # Get base poses for each object (one per object)
        base_poses = []
        for obj_name in names:
            if obj_name == "robot":
                # Get robot base pose from configuration
                pos = torch.tensor(self.robot_config.init_state.pos, device=self.sim_device, dtype=torch.float32)
                rot = torch.tensor(self.robot_config.init_state.rot, device=self.sim_device, dtype=torch.float32)
                pose = torch.cat([pos, rot])  # [7] - [x,y,z,qx,qy,qz,qw]
                base_poses.append(pose)

            elif self._is_scene_object(obj_name):
                # Get scene object pose from scene collection
                scene_collection = self.scene.rigid_objects["usd_scene_objects"]
                default_state = self._get_scene_default_object_state(scene_collection, obj_name)
                pose = default_state[[0, 1, 2, 4, 5, 6, 3]]  # [x,y,z,qx,qy,qz,qw] reorder from wxyz to xyzw
                base_poses.append(pose)

            elif obj_name in self.scene.rigid_objects:
                # Get individual object pose from rigid object
                rigid_object = self.scene.rigid_objects[obj_name]
                default_state = rigid_object.data.default_root_state[0]  # [13]
                pose = default_state[[0, 1, 2, 4, 5, 6, 3]]  # [x,y,z,qx,qy,qz,qw] reorder from wxyz to xyzw
                base_poses.append(pose)

            else:
                available_objects = ["robot"] + list(self.scene.rigid_objects.keys())
                raise KeyError(f"Object '{obj_name}' not found. Available: {available_objects}")

        base_poses_tensor = torch.stack(base_poses)

        # Repeat to match ObjectRegistry index ordering: [obj0_env0, obj0_env1, obj1_env0, obj1_env1, ...]
        return base_poses_tensor.repeat_interleave(len(env_ids), dim=0)

    def _is_scene_object(self, object_name: str) -> bool:
        """Check if an object is part of the USD scene collection - IsaacSim implementation.

        Uses IsaacLab's native RigidObjectCollection methods to determine if an object
        belongs to a scene collection rather than being an individual rigid object.

        Parameters
        ----------
        object_name : str
            Name of the object to check, e.g., "obj0_0"

        Returns
        -------
        bool
            True if object is in a scene collection, False otherwise

        Notes
        -----
        - Currently assumes single scene collection named 'usd_scene_objects'
        - Uses full path name with "/world/" prefix for IsaacLab compatibility
        - Scene collections are loaded from USD/URDF scene files
        """
        collection_name = "usd_scene_objects"  # TODO fix assumption for one scene collection
        scene_collection = self.scene.rigid_objects.get(collection_name, None)
        full_path_name = f"/world/{object_name}"
        return scene_collection and full_path_name in scene_collection.object_names

    def _get_object_index_in_collection(self, object_name: str, scene_collection) -> int:
        """Get object index within scene collection - IsaacSim implementation.

        Uses IsaacLab's native RigidObjectCollection.find_objects() method to locate
        an object within a scene collection and return its internal index.

        Parameters
        ----------
        object_name : str
            Name of the object, e.g., "obj0_0"
        scene_collection : RigidObjectCollection
            The USD scene collection to search within

        Returns
        -------
        int
            Index of the object within the collection

        Raises
        ------
        KeyError
            If object not found in collection

        Notes
        -----
        - Uses full path name with "/world/" prefix for IsaacLab compatibility
        - Returns the first match if multiple objects found
        - Index is used for tensor access within the collection
        """
        # TODO: Fix remove /world prefix due to USD loader coupling
        full_path_name = f"/world/{object_name}"
        obj_indices, obj_names = scene_collection.find_objects(full_path_name)

        if len(obj_indices) == 0:
            available_names = scene_collection.object_names
            raise KeyError(f"Object '{object_name}' not found in collection. Available: {available_names}")

        return obj_indices[0].item()

    def _get_scene_default_object_state(self, scene_collection, object_name: str) -> torch.Tensor:
        """Get initial object state from scene collection - IsaacSim implementation.

        Retrieves the default/initial state for an object within a scene collection
        using IsaacLab's tensor data after simulation initialization.

        NOTE: Returns quat in IsaacSim wxyz format, not ohm xyzw format (internal function)

        Parameters
        ----------
        scene_collection : RigidObjectCollection
            The scene collection containing the object
        object_name : str
            Name of the object to get state for

        Returns
        -------
        torch.Tensor
            Default object state [13] containing position, quaternion, and velocities

        Notes
        -----
        - Must be called after sim.play() when tensor data is available
        - Returns full 13-element state vector from IsaacLab's default_object_state
        - Used internally for initial pose extraction and reset operations
        """
        object_index = self._get_object_index_in_collection(object_name, scene_collection)
        return scene_collection.data.default_object_state[0, object_index]  # [13]

    def _get_object_states(self, object_name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Get object states for any object type - delegates to state adapter.

        Parameters
        ----------
        object_name : str
            Name of the object to query
        env_ids : torch.Tensor
            Environment IDs to query, shape [num_envs], dtype torch.long

        Returns
        -------
        torch.Tensor
            Object states [len(env_ids), 13] containing position, quaternion, and velocities
            in xyzw format (converted by state adapter)
        """
        return self._state_adapter.get_object_states(object_name, env_ids)

    def _write_object_state_unified(self, object_name: str, states: torch.Tensor, env_ids: torch.Tensor):
        """Write object states for any object type - delegates to state adapter."""
        self._state_adapter.write_object_states(object_name, states, env_ids)

    def time(self) -> float:
        """Get current simulation time.

        Returns:
            float: Current simulation time in seconds
        """
        return self.sim.current_time

    def get_dof_forces(self, env_id: int = 0):
        """Get DOF forces for a specific environment.

        This method provides access to measured joint forces. For IsaacSim,
        joint forces are computed from applied torques since direct force
        sensing is not available in the same way as IsaacGym.

        Args:
            env_id: Environment index (default: 0)

        Returns:
            torch.Tensor: Tensor of shape [num_dof] with computed joint forces

        Note:
            IsaacSim doesn't have the same DOF force sensor infrastructure as IsaacGym.
            This implementation returns the applied torques as an approximation.
            For actual force sensing, consider using contact sensors or force/torque sensors.
        """
        # IsaacSim doesn't have direct DOF force sensors like IsaacGym
        # Return the applied torques (which are the commanded forces)
        # This matches the bridge's usage pattern where forces are used for feedback
        if not hasattr(self._robot, "data") or not hasattr(self._robot.data, "applied_torque"):
            logger.warning(
                "DOF forces not directly available in IsaacSim. "
                "Returning zeros. For force feedback, the bridge will use commanded torques."
            )
            return torch.zeros(self.num_dof, device=self.device)

        # Get applied torques which represent the forces being applied to joints
        applied_torques = self._robot.data.applied_torque[env_id, self.dof_ids]
        return applied_torques

    def write_state_updates(self):
        """See base class.

        IsaacSim-specific notes:
        - Uses IsaacLab's scene.write_data_to_sim() for efficient batch synchronization
        - Only performs sync if state adapter indicates dirty state (performance optimization)
        """
        if not self._state_adapter.is_dirty():
            logger.debug("No object state changes to sync")
            return

        logger.debug("Syncing object state changes to simulation")

        # Single call to sync all object state changes
        self.scene.write_data_to_sim()

        # Clear dirty flag via state adapter
        self._state_adapter.clear_dirty()

        logger.debug("All object state changes synced to simulation")
