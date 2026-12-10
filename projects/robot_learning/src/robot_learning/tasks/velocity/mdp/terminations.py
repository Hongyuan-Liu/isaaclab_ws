"""终止项：非期望部位的接触累计达到一定步数才结束回合。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class illegal_reset_contact(ManagerTermBase):
    """躯干等部位接触力超过阈值的步数累计达到 episode_length_threshold，且回合已进行这么多步时终止。

    重置瞬间常有短暂的接触力尖峰；累计计数避免机器人因此被反复重置。
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def __call__(
        self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float, episode_length_threshold: int
    ) -> torch.Tensor:
        forces = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
        touching = (forces.norm(dim=-1).amax(dim=1) > threshold).any(dim=1)
        self.count += touching.long()
        return (self.count >= episode_length_threshold) & (env.episode_length_buf >= episode_length_threshold)

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        self.count[slice(None) if env_ids is None else env_ids] = 0
