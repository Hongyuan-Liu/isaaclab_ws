import gymnasium as gym
import g1_velocity_tracking.tasks

def test_task_registrations():
    assert gym.spec('G1VelocityTracking-Flat-G1').entry_point == 'isaaclab.envs:ManagerBasedRLEnv'
