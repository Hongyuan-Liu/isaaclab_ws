"""一次性构建记录：仅写入获分配的07—11专题；不作为运行入口。"""
from pathlib import Path
import shutil

ROOT = Path('/mnt/data2/home/liuhongyuan/workspace/isaaclab_ws')
SOURCE = ROOT / 'projects/g1_locomotion'
CHAPTERS = [
    (7, '07_commands_actions', 'g1_command_control', 'G1CommandControl-Velocity-G1', '速度命令与关节位置动作'),
    (8, '08_observations', 'g1_observation_lab', 'G1ObservationLab-Velocity-G1', '观测缩放噪声与历史'),
    (9, '09_rewards_terminations', 'g1_reward_design', 'G1RewardDesign-Velocity-G1', '奖励终止与MDP函数'),
    (10, '10_events_randomization', 'g1_randomization', 'G1Randomization-Velocity-G1', '事件随机化重置与推扰'),
    (11, '11_curriculum', 'g1_curriculum', 'G1Curriculum-Velocity-G1', '课程与难度调整'),
]
for number, topic, package, task_id, title in CHAPTERS:
    project = ROOT / 'topics' / topic / package
    # 只删除本次官方生成器初始化的子仓库及占位任务，不触碰主仓库。
    for name in ('.git', 'src', 'scripts', 'tests'):
        path = project / name
        if path.exists():
            shutil.rmtree(path)
    src = project / 'src' / package
    shutil.copytree(SOURCE / 'src/g1_locomotion', src, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for file in src.rglob('*.py'):
        file.write_text(file.read_text().replace('g1_locomotion', package).replace('G1Locomotion-Velocity-Flat-G1', task_id))
    cfg = src / 'tasks/velocity/config/g1'
    if number < 11:
        (cfg / 'curriculum_cfg.py').write_text('"""本章尚未启用课程；专题11再按成绩调整范围。"""\n\nfrom isaaclab.utils import configclass\n\n\n@configclass\nclass CurriculumCfg:\n    terrain = None\n    velocity = None\n')
        (src / 'tasks/velocity/mdp/curricula.py').unlink()
        mdp_init = src / 'tasks/velocity/mdp/__init__.py'
        mdp_init.write_text(mdp_init.read_text().replace('from .curricula import lin_vel_cmd_levels\n', ''))
    if number < 10:
        (cfg / 'events_cfg.py').write_text('''"""确定性回合重置；物理随机化和推扰在专题10加入。"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


@configclass
class EventsCfg:
    root_state = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "pose_range": {}, "velocity_range": {}},
    )
    joint_state = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "position_range": (1.0, 1.0), "velocity_range": (1.0, 1.0)},
    )
''')
    if number < 9:
        text = (cfg / 'rewards_cfg.py').read_text()
        text = text[:text.index('    vertical_velocity =')]
        text = text.replace('from ... import mdp as task_mdp\n', '')
        text = text.replace('feet_slide, track_lin_vel_xy_yaw_frame_exp', 'track_lin_vel_xy_yaw_frame_exp')
        text = text.replace(f'from {package}.assets.g1 import FEET_NAMES\n', '')
        start = text.index('def feet_sensor():')
        end = text.index('@configclass', start)
        text = text[:start] + text[end:]
        (cfg / 'rewards_cfg.py').write_text(text)
        (cfg / 'terminations_cfg.py').write_text('''"""本章只保留20秒时间截断；失败判据在专题09展开。"""

from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass


@configclass
class TerminationsCfg:
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)
''')
        (src / 'tasks/velocity/mdp/rewards.py').unlink()
        (src / 'tasks/velocity/mdp/__init__.py').write_text('"""本章直接复用官方MDP函数，尚无自定义任务函数。"""\n')
    if number == 7:
        obs = (cfg / 'observations_cfg.py').read_text()
        obs = obs.replace('self.history_length = 5', 'self.history_length = 0').replace('self.enable_corruption = True', 'self.enable_corruption = False')
        obs = obs.replace('actor/critic输入、噪声、缩放和五步历史', '控制所需的最小单帧输入；专题08再展开噪声与历史')
        (cfg / 'observations_cfg.py').write_text(obs)
    # 每章日志分开；环境任务语义不因日志名改变。
    agent = cfg / 'agents/rsl_rl_ppo_cfg.py'
    agent.write_text(agent.read_text().replace('experiment_name = "g1_velocity"', f'experiment_name = "{package}"'))
    scripts = project / 'scripts'
    scripts.mkdir()
    for name in ('train.py', 'play.py'):
        shutil.copy2(SOURCE / 'scripts' / name, scripts / name)
    # 修复生成器在当前三级专题层次的本地框架路径。
    toml = project / 'pyproject.toml'
    toml.write_text(toml.read_text().replace('../../IsaacLab', '../../../IsaacLab'))
    docs = ROOT / 'topics' / topic / 'docs'
    docs.mkdir(exist_ok=True)
    (project / 'README.md').write_text(f'''# {package}

专题{number:02d}：{title}的独立Manager-based工程，由本地v3.0.0官方External生成器创建。

教程见[《{title}》](../docs/{title}.md)。任务ID：`{task_id}`；Python包：`{package}`。
模型、来源说明及相对USD依赖均保存在本工程`src/{package}/assets/data/`。

从工作区根目录执行：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/{topic}/{package}
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/{topic}/{package}/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`scripts/train.py`和`scripts/play.py`为官方训练/回放CLI的薄入口；训练日志归本工程。有限步检查不证明策略已学会行走。
''')
print('Prepared', len(CHAPTERS), 'independent Manager-based projects')
