import os,sys,json,types
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch,numpy as np,onnx,onnxruntime as ort
from omegaconf import OmegaConf
from ohm.distill.dagger.policy import load_student
torch.set_num_threads(4)
path='logs/dagger/2026.10.27/11.26.10_all_obj_interaction/checkpoints/best.ckpt'
out=os.path.dirname(path)+'/onnx';os.makedirs(out,exist_ok=True)
m,c,_=load_student(checkpoint=path,device='cpu');m.eval()
spec=[]
for k,v in c.shape_meta.obs.items():
    enabled={'observation_pointcloud':m.obs_encoder.use_observation_pointcloud,'synthetic_robot_pointcloud':m.obs_encoder.use_robot_pc,'depth_image':m.obs_encoder.use_depth}.get(k,True)
    if enabled: spec.append(('obs',k,[1,m.n_prio_steps if k in ('proprio','sequence_onehot') else m.n_obs_steps,*list(v.shape)]))
for group,n in [('cond',m.horizon),('future',len(m.future_cond_offsets))]:
    if not n: continue
    for k,v in c.shape_meta.cond.items():
        if m.mask_vis_cond and k!='motion_condition':continue
        spec.append((group,k,[1,n,*list(v.shape)]))
def sample(self,condition_data,condition_mask,**kw):
    x=self.export_noise
    self.noise_scheduler.set_timesteps(self.num_inference_steps)
    for t in self.noise_scheduler.timesteps:
        pred=self.model(sample=x,timestep=t,local_cond=kw.get('local_cond'),global_cond=kw.get('global_cond'))
        x=self.noise_scheduler.step(pred,t,x).prev_sample
    return x
m.conditional_sample=types.MethodType(sample,m)
class Wrapper(torch.nn.Module):
    def __init__(self):super().__init__();self.policy=m
    def forward(self,*args):
        d={g:{} for g in ('obs','cond','future')}
        for (g,k,s),v in zip(spec,args):d[g][k]=v
        self.policy.export_noise=args[-1]
        r=self.policy.predict_action(d['obs'],d['cond'],d['future'] or None)
        return r['action'],r['action_pred']
w=Wrapper().eval();names=[g+'__'+k for g,k,s in spec]+['initial_noise']
args=tuple(torch.randn(*s)*0.1 for g,k,s in spec)+(torch.randn(1,m.horizon,m.action_dim),)
meta={'inputs':dict(zip(names,[list(a.shape) for a in args])),'num_inference_steps':m.num_inference_steps,'action_start_index':m.action_start_index,'n_action_steps':m.n_action_steps,'weights':'ema_model','fixed_batch':1}
open(out+'/interface.json','w').write(json.dumps(meta,indent=2));open(out+'/checkpoint_config.yaml','w').write(OmegaConf.to_yaml(c,resolve=False))
print(meta,flush=True)
with torch.no_grad():
    torch.onnx.export(w,args,out+'/policy.onnx',input_names=names,output_names=['action','action_pred'],opset_version=17,dynamo=False)
onnx.checker.check_model(out+'/policy.onnx')
opts=ort.SessionOptions();opts.intra_op_num_threads=4
sess=ort.InferenceSession(out+'/policy.onnx',sess_options=opts,providers=['CPUExecutionProvider'])
checks=[]
for seed in (1,2,3):
    torch.manual_seed(seed);a=tuple(torch.randn_like(x)*0.1 for x in args[:-1])+(torch.randn_like(args[-1]),)
    with torch.no_grad(): ref=w(*a)
    got=sess.run(None,{n:x.numpy() for n,x in zip(names,a) if n in {i.name for i in sess.get_inputs()}})
    errs=[float(np.max(np.abs(x.numpy()-y))) for x,y in zip(ref,got)]
    for x,y in zip(ref,got):np.testing.assert_allclose(x.numpy(),y,rtol=1e-3,atol=1e-4)
    checks.append({'seed':seed,'max_abs_errors':errs})
open(out+'/validation.json','w').write(json.dumps(checks,indent=2));print('SUCCESS',checks,flush=True)
