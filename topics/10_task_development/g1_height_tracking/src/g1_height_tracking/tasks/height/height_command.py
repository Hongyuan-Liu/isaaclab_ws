"""本例的一维高度命令：配置描述范围，运行类只采样目标，不写机器人状态。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class HeightCommandCfg(CommandTermCfg):
    # 字符串由框架instantiate解析，避免配置导入时构造运行对象。
    class_type: str = 'g1_height_tracking.tasks.height.height_command:HeightCommand'
    resampling_time_range: tuple[float, float] = (3.0, 5.0)  # 每个副本独立保持目标3–5s。
    height_range: tuple[float, float] = (0.72, 0.80)         # 根链接原点距z=0平地的目标高度，m。


class HeightCommand(CommandTerm):
    """CommandManager在重置及计时到期时调用；command形状为(N,1)，单位m。"""

    def __init__(self, cfg: HeightCommandCfg, env: ManagerBasedRLEnv):
        if not 0.5 < cfg.height_range[0] <= cfg.height_range[1] < 1.0:
            raise ValueError('高度范围应有序且位于(0.5,1.0)m内')
        super().__init__(cfg, env)
        self._height = torch.zeros((self.num_envs, 1), device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._height

    def _resample_command(self, env_ids: torch.Tensor | slice) -> None:
        count = self._height[env_ids].shape[0]
        # 必须赋值回原张量；高级索引产生副本，不能只对索引结果原地uniform_。
        self._height[env_ids, 0] = torch.empty(count, device=self.device).uniform_(*self.cfg.height_range)

    def _update_command(self) -> None:
        pass  # 两次采样之间保持目标，不需要坐标变换或逐步修改。

    def _update_metrics(self) -> None:
        pass  # 正式误差由评估入口统计，训练奖励由RewardManager记录。
