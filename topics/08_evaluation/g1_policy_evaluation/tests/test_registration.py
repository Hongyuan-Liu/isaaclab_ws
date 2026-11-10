import gymnasium as gym
import g1_policy_evaluation.tasks

def test_task_registrations():
    assert gym.spec('G1PolicyEvaluation-Stand-G1').entry_point == 'isaaclab.envs:ManagerBasedRLEnv'
