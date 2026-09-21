"""Regression tests for the two FPS conventions and exact terrain transforms."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
import trimesh

from ohm.retarget.data_conversion.convert_data_format_mj import MotionLoader
from postprocess_hf_robot_terrain import build_scene, transform


class HFTerrainTests(unittest.TestCase):
    def test_fps_and_root_conventions(self):
        with tempfile.TemporaryDirectory() as td:
            robot = np.zeros((4, 36)); robot[:, :3] = [1, 2, 3]; robot[:, 3] = 1
            hf = np.concatenate([robot[:, 3:7], robot[:, :3], robot[:, 7:]], axis=1)
            loaders = []
            for name, qpos, fps, published in [('legacy', robot, 1/60, False), ('ohm', robot, 60, False), ('hf', hf, 60, True)]:
                p = Path(td)/(name+'.npz');np.savez(p,qpos=qpos,fps=fps)
                loader = MotionLoader(str(p),30,50,torch.device('cpu'),None,False,published)
                self.assertEqual(loader.input_fps,60)
                self.assertAlmostEqual(loader.input_dt,1/60)
                self.assertAlmostEqual(loader.duration,3/60)
                np.testing.assert_allclose(loader.motion_base_poss_input.numpy(),robot[:,:3])
                np.testing.assert_allclose(loader.motion_base_rots_input.numpy(),robot[:,3:7])
                loaders.append(loader)
            self.assertEqual(loaders[0].input_frames,loaders[1].input_frames)

    def test_scaled_rotated_translated_terrain(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            mesh=trimesh.creation.box(extents=[1,2,3]);mesh.export(root/'box.obj')
            urdf=root/'terrain.urdf'
            urdf.write_text('''<robot name="fixture"><link name="box"><collision>
            <origin xyz="0.1 0.2 0.3" rpy="0.1 0 0"/><geometry>
            <mesh filename="box.obj" scale="0.7 0.7 0.56"/></geometry>
            </collision></link><joint name="fixed" type="fixed">
            <parent link="world"/><child link="box"/>
            <origin xyz="2 3 4" rpy="0 0 0.4"/></joint></robot>''')
            scene=root/'scene.xml';self.assertEqual(build_scene(urdf,scene),1)
            m=mujoco.MjModel.from_xml_path(str(scene));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
            gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'terrain_geom_0');mid=m.geom_dataid[gid]
            verts=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            actual=verts@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]
            xml=ET.parse(urdf)
            pose=transform(xml.find('joint/origin'))@transform(xml.find('link/collision/origin'))
            expected=(mesh.vertices*np.array([.7,.7,.56]))@pose[:3,:3].T+pose[:3,3]
            np.testing.assert_allclose(actual.min(0),expected.min(0),atol=1e-6)
            np.testing.assert_allclose(actual.max(0),expected.max(0),atol=1e-6)
            self.assertEqual(m.nq,36)


if __name__ == '__main__':
    unittest.main()
