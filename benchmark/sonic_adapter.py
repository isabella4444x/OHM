"""Frozen default SONIC ONNX G1 policy adapted to OHM's 29-DoF order.

The encoder/decoder observations follow NVIDIA's g1_deploy_onnx_ref registry.
This module intentionally fails on unexpected dimensions or robot joint order.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort
import torch
from scipy.spatial.transform import Rotation

MODEL = Path(os.environ.get('SONIC_MODEL_DIR', '/home/jinxian/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release'))
MJ_TO_IL = np.array([0,3,6,9,13,17,1,4,7,10,14,18,2,5,8,11,15,19,21,23,25,27,12,16,20,22,24,26,28])
IL_TO_MJ = np.argsort(MJ_TO_IL)
DEFAULT_MJ = np.array([-.312,0,0,.669,-.363,0,-.312,0,0,.669,-.363,0,0,0,0,.2,.2,0,.6,0,0,0,.2,-.2,0,.6,0,0,0],np.float32)
MOTOR_TYPE = [22,22,14,22,50,50,22,22,14,22,50,50,14,50,50,50,50,50,50,50,40,40,50,50,50,50,50,40,40]
MOTOR = {22:(139,.025101925),14:(88,.010177520),50:(25,.003609725),40:(5,.00425)}
SCALE_MJ = np.array([.25*MOTOR[t][0]/(MOTOR[t][1]*(20*np.pi)**2) for t in MOTOR_TYPE],np.float32)
ENC_LAYOUT = [('mode',4),('q',290),('dq',290),('zfuture',10),('z',1),('ori',6),('orifuture',60),('lowerq',120),('lowerdq',120),('vrpos',9),('vrori',12),('smpl',720),('smplori',60),('wristq',60)]
assert sum(d for _,d in ENC_LAYOUT)==1762

class SonicG1:
    def __init__(self, env, motion):
        if list(env.dof_names) != list(env.robot_config.dof_names):
            raise ValueError('OHM DOF order differs from robot config')
        if env.num_dof != 29 or env.dim_actions != 29:
            raise ValueError('SONIC requires G1 29-DoF position actions')
        if not hasattr(motion,'_env_reference_joint_pos'):
            raise ValueError('Expected OHM MultiMotionCommand fixed references')
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2
        self.enc=ort.InferenceSession(str(MODEL/'model_encoder.onnx'),opts,providers=['CPUExecutionProvider'])
        self.dec=ort.InferenceSession(str(MODEL/'model_decoder.onnx'),opts,providers=['CPUExecutionProvider'])
        if self.enc.get_inputs()[0].shape[-1]!=1762 or self.dec.get_inputs()[0].shape[-1]!=994:
            raise ValueError('Unexpected SONIC ONNX input shape')
        self.n=env.num_envs
        self.hist=deque(maxlen=10)
        self.last=np.zeros((self.n,29),np.float32)
        self.offset=np.cumsum([0]+[d for _,d in ENC_LAYOUT])
    @staticmethod
    def array(x):
        return x.detach().cpu().numpy().astype(np.float32)
    def act(self,env,motion):
        n=self.n
        offsets=motion._env_reference_offsets().detach().cpu().numpy().astype(int)
        lengths=motion.env_reference_lengths.detach().cpu().numpy().astype(int)
        ids=np.arange(n)[:,None]
        future=np.minimum(offsets[:,None]+5*np.arange(10)[None,:],lengths[:,None]-1)
        qref=self.array(motion._env_reference_joint_pos)[ids,future][:,:,IL_TO_MJ]
        dqref=self.array(motion._env_reference_joint_vel)[ids,future][:,:,IL_TO_MJ]
        refquat=self.array(motion._env_reference_body_quat)[ids,future,motion._trajectory_root_tracked_index]
        robotquat=self.array(motion.robot_root_quat_w)
        relative=(Rotation.from_quat(robotquat[:,None,:].repeat(10,axis=1).reshape(-1,4)).inv()*Rotation.from_quat(refquat.reshape(-1,4))).as_matrix()[:,:,:2].reshape(n,60).astype(np.float32)
        parts={'mode':np.zeros((n,4),np.float32),'q':qref.reshape(n,-1),'dq':dqref.reshape(n,-1),'orifuture':relative}
        encoder=np.zeros((n,1762),np.float32)
        for i,(name,dim) in enumerate(ENC_LAYOUT):
            if name in parts: encoder[:,self.offset[i]:self.offset[i+1]]=parts[name]
        q=self.array(motion.robot_joint_pos)[:,IL_TO_MJ]-DEFAULT_MJ[IL_TO_MJ]
        dq=self.array(motion.robot_joint_vel)[:,IL_TO_MJ]
        ang=self.array(motion.robot_root_ang_vel_w)
        ang=Rotation.from_quat(robotquat).inv().apply(ang).astype(np.float32)
        gravity=Rotation.from_quat(robotquat).inv().apply(np.tile([0,0,-1],(n,1))).astype(np.float32)
        self.hist.append((ang,q,dq,self.last.copy(),gravity))
        history=list(self.hist)
        while len(history)<10: history.insert(0,history[0])
        hist=np.concatenate([np.stack([x[k] for x in history],axis=1).reshape(n,-1) for k in range(5)],axis=1)
        out=np.empty((n,29),np.float32)
        for i in range(n):
            token=self.enc.run(None,{'obs_dict':encoder[i:i+1]})[0]
            raw=self.dec.run(None,{'obs_dict':np.concatenate([token,hist[i:i+1]],axis=1)})[0][0]
            out[i]=raw[MJ_TO_IL]
            self.last[i]=raw
        target=DEFAULT_MJ+out*SCALE_MJ
        if not np.isfinite(target).all(): raise ValueError('SONIC produced nonfinite action')
        default=self.array(env.default_dof_pos)
        scale=self.array(env.action_scales)
        action=(target-default)/scale
        return torch.as_tensor(action,device=env.device,dtype=torch.float32)
