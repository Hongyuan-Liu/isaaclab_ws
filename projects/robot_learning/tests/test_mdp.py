"""粗糙地形任务 MDP 函数：用伪造的环境数据检查计算结果，不启动仿真。"""

import unittest
from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from robot_learning.tasks.velocity.mdp import (
    ground_height_below,
    illegal_reset_contact,
    safe_height_scan,
    swing_clearance,
)


def wrap(tensor):
    """模仿 Isaac Lab 3.0 的数据字段：数值通过 .torch 读取。"""
    return SimpleNamespace(torch=tensor)


def scan_env(pos_z, hits_z):
    hits = torch.zeros(1, len(hits_z), 3)
    hits[0, :, 2] = torch.tensor(hits_z)
    data = SimpleNamespace(pos_w=wrap(torch.tensor([[0.0, 0.0, pos_z]])), ray_hits_w=wrap(hits))
    return SimpleNamespace(scene=SimpleNamespace(sensors={"height_scanner": SimpleNamespace(data=data)}))



class SceneDict(dict):
    """同时支持 scene["robot"] 和 scene.sensors 的伪场景。"""


def make_scene(entities, sensors):
    scene = SceneDict(entities)
    scene.sensors = sensors
    return scene


def contact_env(num_envs=1):
    sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w_history=None))
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        scene=make_scene({}, {"contact_forces": sensor}),
    )
    return env, sensor


def set_contact(env, sensor, force, ep_len):
    history = torch.zeros(1, 3, 1, 3)
    history[0, 0, 0, 2] = force
    sensor.data.net_normal_forces_w_history = wrap(history)
    env.episode_length_buf[:] = ep_len


class HeightScanTests(unittest.TestCase):
    def test_safe_height_scan_handles_miss_and_nan(self):
        env = scan_env(pos_z=1.0, hits_z=[0.0, float("inf"), float("nan")])
        out = safe_height_scan(env, SceneEntityCfg("height_scanner"))
        torch.testing.assert_close(out, torch.tensor([[0.5, -1.0, 0.0]]))


class GroundHeightTests(unittest.TestCase):
    def test_picks_nearest_finite_hit(self):
        hits = torch.tensor([[[0.0, 0.0, 0.10], [0.1, 0.0, float("inf")], [1.0, 0.0, 0.30]]])
        query = torch.tensor([[[0.09, 0.0], [0.9, 0.0]]])
        torch.testing.assert_close(ground_height_below(hits, query), torch.tensor([[0.10, 0.30]]))

    def test_all_missing_is_zero(self):
        hits = torch.full((1, 3, 3), float("inf"))
        torch.testing.assert_close(ground_height_below(hits, torch.zeros(1, 2, 2)), torch.zeros(1, 2))


class SwingClearanceTests(unittest.TestCase):
    def setUp(self):
        feet = torch.tensor([[[0.0, 0.1, 0.3], [0.0, -0.1, 0.3]]])
        vel = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=wrap(feet), body_lin_vel_w=wrap(vel)))
        hits = torch.tensor([[[0.0, 0.1, 0.2], [0.0, -0.1, 0.2]]])
        scanner = SimpleNamespace(data=SimpleNamespace(ray_hits_w=wrap(hits)))
        self.env = SimpleNamespace(scene=make_scene({"robot": robot}, {"height_scanner": scanner}))
        self.feet = SceneEntityCfg("robot")
        self.feet.body_ids = [0, 1]
        self.params = {"target_height": 0.1, "std": 0.05, "tanh_mult": 2.0}

    def test_relative_to_ground(self):
        # 脚的世界高度 0.3，脚下地面 0.2：相对高度 0.1 正好等于目标，得分为 1。
        out = swing_clearance(self.env, self.feet, sensor_cfg=SceneEntityCfg("height_scanner"), **self.params)
        torch.testing.assert_close(out, torch.ones(1))

    def test_world_height_without_sensor(self):
        out = swing_clearance(self.env, self.feet, **self.params)
        self.assertLess(out.item(), 1.0)


class IllegalResetContactTests(unittest.TestCase):
    def test_counts_then_terminates_and_resets(self):
        env, sensor = contact_env()
        cfg = SimpleNamespace(params={})
        params = {"sensor_cfg": SceneEntityCfg("contact_forces"), "threshold": 1.0, "episode_length_threshold": 5}
        term = illegal_reset_contact(cfg, env)
        for step in range(4):
            set_contact(env, sensor, force=10.0, ep_len=step + 1)
            self.assertFalse(term(env, **params).item())
        set_contact(env, sensor, force=10.0, ep_len=5)
        self.assertTrue(term(env, **params).item())
        term.reset(None)
        set_contact(env, sensor, force=10.0, ep_len=6)
        self.assertFalse(term(env, **params).item())

    def test_small_force_never_counts(self):
        env, sensor = contact_env()
        term = illegal_reset_contact(SimpleNamespace(params={}), env)
        params = {"sensor_cfg": SceneEntityCfg("contact_forces"), "threshold": 1.0, "episode_length_threshold": 5}
        for step in range(10):
            set_contact(env, sensor, force=0.5, ep_len=step + 1)
            self.assertFalse(term(env, **params).item())


if __name__ == "__main__":
    unittest.main()
