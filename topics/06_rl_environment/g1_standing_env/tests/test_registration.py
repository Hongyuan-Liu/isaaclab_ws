# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import g1_standing_env.tasks  # noqa: F401


def test_task_registrations():
    """站立任务应指向真实环境与本包配置；本章尚未接入算法。"""
    spec = gym.spec("G1StandingEnv-Stand-G1")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs == {
        "env_cfg_entry_point": "g1_standing_env.tasks.standing.config.g1.env_cfg:G1StandingEnvCfg"
    }
    assert spec.disable_env_checker

