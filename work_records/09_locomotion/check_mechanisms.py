"""命令、85维观测、接触数据和速度奖励的真实机制检查。"""
import json
import torch
from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab.envs import mdp
from g1_velocity_tracking.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg

cfg=G1VelocityEnvCfg()
cfg.scene.num_envs=4
env=None
with launch_simulation(cfg,{'device':'cuda:0','visualizer':[]}):
 try:
  env=instantiate(cfg)
  obs,_=env.reset(seed=42)
  assert obs['policy'].shape==(4,85) and env.action_manager.total_action_dim==12
  for _ in range(20): obs,reward,terminated,truncated,info=env.step(torch.zeros((4,12),device=env.device))
  commands=env.command_manager.get_command('base_velocity')
  assert torch.equal(obs['policy'][:,80:83],commands)
  sensor=env.scene.sensors['contact_forces']
  feet,names=sensor.find_bodies(['left_ankle_roll_link','right_ankle_roll_link'],preserve_order=True)
  forces=sensor.data.net_normal_forces_w.torch[:,feet]
  contact=(forces.norm(dim=-1)>1).float()
  assert torch.equal(contact,obs['policy'][:,83:85]) and contact.any()
  velocity=env.scene['robot'].data.root_com_lin_vel_b.torch
  actual=mdp.track_lin_vel_xy_exp(env,std=.15,command_name='base_velocity')
  expected=torch.exp(-(commands[:,:2]-velocity[:,:2]).square().sum(1)/.15**2)
  assert torch.allclose(actual,expected)
  before=env.scene['robot'].data.root_com_vel_w.torch.clone()
  env.command_manager.compute(dt=6.0)
  assert torch.equal(before,env.scene['robot'].data.root_com_vel_w.torch)
  assert torch.isfinite(obs['policy']).all()
  print('[MECHANISMS] '+json.dumps({'obs':[4,85],'feet':names,'force_shape':list(forces.shape),
      'contacts':contact.tolist(),'tracking_reward':actual.tolist(),'new_commands':env.command_manager.get_command('base_velocity').tolist()}),flush=True)
 finally:
  if env is not None: env.close()
  else: SimulationContext.clear_instance()
