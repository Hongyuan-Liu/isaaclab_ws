import gymnasium as gym
import g1_height_tracking.tasks

def test_task_registrations():
    assert gym.spec('G1HeightTracking-Flat-G1').entry_point == 'isaaclab.envs:ManagerBasedRLEnv'
