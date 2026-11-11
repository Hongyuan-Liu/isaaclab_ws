"""07—11章节的配置与隔离机制验收；不启动物理或访问CUDA。"""

import ast
import hashlib
import importlib
import json
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.events import apply_external_force_torque, push_by_setting_velocity
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import configclass
from isaaclab.utils.buffers import CircularBuffer
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel


ROOT = Path(__file__).resolve().parents[2]
CHAPTERS = [
    ("07_commands_actions", "g1_command_control", "G1CommandControl", 0, 3, 1, 2, 0),
    ("08_observations", "g1_observation_lab", "G1ObservationLab", 5, 3, 1, 2, 0),
    ("09_rewards_terminations", "g1_reward_design", "G1RewardDesign", 5, 19, 3, 2, 0),
    ("10_events_randomization", "g1_randomization", "G1Randomization", 5, 19, 3, 6, 0),
    ("11_curriculum", "g1_curriculum", "G1Curriculum", 5, 19, 3, 6, 2),
]


def configured_terms(cfg):
    return {key: value for key, value in vars(cfg).items() if value is not None and not key.startswith("_")}


def check_chapters():
    packages = {item[1] for item in CHAPTERS}
    for topic, package, task, history, rewards, terminations, events, curriculum in CHAPTERS:
        project = ROOT / "topics" / topic / package
        sys.path.insert(0, str(project / "src"))
        importlib.import_module(f"{package}.tasks")
        cfg = parse_env_cfg(f"{task}-Velocity-G1", device="cpu", num_envs=4)
        assert cfg.class_type == "isaaclab.envs.manager_based_rl_env:ManagerBasedRLEnv", cfg.class_type
        assert cfg.sim.dt == 0.005 and cfg.decimation == 4 and cfg.episode_length_s == 20
        assert cfg.actions.joint_position.scale == 0.25
        assert cfg.actions.joint_position.clip is None and cfg.actions.joint_position.use_default_offset
        assert cfg.observations.policy.history_length == cfg.observations.critic.history_length == history
        assert len(configured_terms(cfg.rewards)) == rewards
        assert len(configured_terms(cfg.terminations)) == terminations
        assert len(configured_terms(cfg.events)) == events
        assert len(configured_terms(cfg.curriculum)) == curriculum
        assert cfg.scene.terrain.terrain_generator.curriculum == (curriculum > 0)
        for file in project.rglob("*.py"):
            code = file.read_text()
            tree = ast.parse(code, filename=str(file))
            compile(tree, str(file), "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    assert not any(module.startswith(other) for other in packages - {package}), file
                elif isinstance(node, ast.Import):
                    assert not any(alias.name.startswith(other) for alias in node.names for other in packages - {package}), file
        manifest_path = project / "src" / package / "assets/data/g1_29dof/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for name, expected in manifest["files"].items():
            data = (manifest_path.parent / name).read_bytes()
            assert len(data) == expected["bytes"]
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        for name, source in metadata["tool"]["uv"]["sources"].items():
            if "path" in source:
                assert (project / source["path"]).exists(), (name, source)
        docs = list((ROOT / "topics" / topic / "docs").glob("*.md")) + [project / "README.md"]
        for file in docs:
            for target in re.findall(r"\]\(([^)]+)\)", file.read_text()):
                if "://" not in target and not target.startswith("#"):
                    assert (file.parent / target.split("#")[0]).exists(), (file, target)
        print(f"PASS {topic}: cfg, syntax, independent imports, 4 USD hashes, uv sources, links")


def fixed_observation(env):
    return env.value


@configclass
class ProbeGroupCfg(ObservationGroupCfg):
    sample = ObservationTermCfg(func=fixed_observation, noise=UniformNoiseCfg(n_min=0.2, n_max=0.2), clip=(-1.0, 1.0), scale=0.2)

    def __post_init__(self):
        self.enable_corruption = True
        self.history_length = 5


def check_transforms():
    action = object.__new__(JointPositionAction)
    action.cfg = SimpleNamespace(clip={".*": (-0.5, 0.5)})
    action._raw_actions = torch.zeros(1, 2)
    action._scale = 0.25
    action._offset = torch.tensor([[0.3, -0.3]])
    action._clip = torch.tensor([[[-0.5, 0.5], [-0.5, 0.5]]])
    action.process_actions(torch.tensor([[1.0, -1.0]]))
    torch.testing.assert_close(action.processed_actions, torch.tensor([[0.5, -0.5]]))
    env = SimpleNamespace(num_envs=2, device="cpu", sim=SimpleNamespace(is_playing=lambda: True), value=torch.full((2, 1), 0.9))
    manager = ObservationManager({"probe": ProbeGroupCfg()}, env)
    result = manager.compute()["probe"]
    # (0.9 + 0.2) clips to 1, then scales to 0.2 and fills all five history slots.
    torch.testing.assert_close(result, torch.full((2, 5), 0.2))
    buffer = CircularBuffer(5, 2, "cpu", stack_dim=1)
    for value in range(5):
        buffer.append(torch.tensor([[value], [value + 10.0]]))
    torch.testing.assert_close(buffer.buffer[0, :, 0], torch.arange(5.0))
    buffer.reset([0])
    buffer.append(torch.tensor([[99.0], [15.0]]))
    torch.testing.assert_close(buffer.buffer[0, :, 0], torch.full((5,), 99.0))
    torch.testing.assert_close(buffer.buffer[1, :, 0], torch.arange(11.0, 16.0))
    print("PASS actual JointAction affine/clip, ObservationManager noise/clip/scale/history, CircularBuffer local reset")


def check_events():
    class ProbeAsset:
        device = "cpu"
        num_bodies = 1
        data = SimpleNamespace(root_vel_w=SimpleNamespace(torch=torch.tensor([[0.8, 0.3, 0.2, 0.1, 0.4, 0.5]])))

        def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
            self.written = root_velocity.clone()

    asset = ProbeAsset()
    env = SimpleNamespace(scene={"robot": asset}, num_envs=1)
    push_by_setting_velocity(env, torch.tensor([0]), {"x": (-0.2, -0.2)})
    torch.testing.assert_close(asset.written, torch.tensor([[0.6, 0.3, 0.2, 0.1, 0.4, 0.5]]))
    # Zero ranges return before touching any wrench API; they do not actively clear an existing wrench.
    apply_external_force_torque(env, torch.tensor([0]), (0.0, 0.0), (0.0, 0.0))
    print("PASS actual push_by_setting_velocity adds delta, missing axes unchanged; zero wrench is no-op")


def check_curriculum():
    module = importlib.import_module("g1_curriculum.tasks.velocity.mdp.curricula")
    command = SimpleNamespace(cfg=SimpleNamespace(
        ranges=SimpleNamespace(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)),
        limit_ranges=SimpleNamespace(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3))))
    sums = torch.tensor([16.0, 0.0], dtype=torch.float64)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: command),
        reward_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(weight=1.0), _episode_sums={"track_linear": sums}),
        max_episode_length_s=20.0, max_episode_length=1000, common_step_counter=1000, device="cpu")

    def run():
        return module.lin_vel_cmd_levels(env, torch.tensor([0]), "base_velocity", "track_linear", 0.8, 0.1)

    run()
    assert command.cfg.ranges.lin_vel_x == (-0.1, 0.1)  # equality does not pass the strict threshold
    sums[0] = 16.2
    env.common_step_counter = 999
    run()
    assert command.cfg.ranges.lin_vel_x == (-0.1, 0.1)
    env.common_step_counter = 1000
    run()
    torch.testing.assert_close(torch.tensor(command.cfg.ranges.lin_vel_x), torch.tensor([-0.2, 0.2]))
    for _ in range(20):
        run()
    torch.testing.assert_close(torch.tensor(command.cfg.ranges.lin_vel_x), torch.tensor([-0.5, 1.0]))
    torch.testing.assert_close(torch.tensor(command.cfg.ranges.lin_vel_y), torch.tensor([-0.3, 0.3]))
    assert command.cfg.ranges.ang_vel_z == (-0.1, 0.1)
    print("PASS actual curriculum strict threshold, selected reset batch, step boundary, xy clamp, unchanged yaw")


def check_terrain():
    class ProbeTerrain:
        cfg = SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0)))
        terrain_levels = torch.tensor([0, 4, 4, 8, 7])
        terrain_types = torch.zeros(5, dtype=torch.long)
        max_terrain_level = 9
        terrain_origins = torch.arange(27.0).reshape(9, 1, 3)
        env_origins = torch.zeros(5, 3)

        def update_env_origins(self, env_ids, move_up, move_down):
            self.up, self.down = move_up.clone(), move_down.clone()
            TerrainImporter.update_env_origins(self, env_ids, move_up, move_down)

    class ProbeScene(dict):
        pass

    terrain = ProbeTerrain()
    scene = ProbeScene(robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(
        torch=torch.tensor([[0.0, 0, 0], [4.0, 0, 0], [4.1, 0, 0], [4.1, 0, 0], [0.0, 0, 0]])))))
    scene.env_origins = torch.zeros(5, 3)
    scene.terrain = terrain
    env = SimpleNamespace(scene=scene, max_episode_length_s=20.0,
        command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([[1.0, 0, 0]]).repeat(5, 1)))
    result = terrain_levels_vel(env, torch.arange(4))
    assert terrain.up.tolist() == [False, False, True, True]
    assert terrain.down.tolist() == [True, True, False, False]  # even d=4.1<10, up takes priority
    assert terrain.terrain_levels[0] == 0 and terrain.terrain_levels[1] == 3 and terrain.terrain_levels[2] == 5
    assert 0 <= terrain.terrain_levels[3] < 9
    assert terrain.terrain_levels[4] == 7
    torch.testing.assert_close(result, terrain.terrain_levels.float().mean())
    print("PASS actual terrain curriculum strict distance threshold, up priority, floor, random legal overflow, all-env mean")


def check_reference():
    reference = ROOT / "projects/g1_locomotion/src/g1_locomotion"
    chapter = ROOT / "topics/11_curriculum/g1_curriculum/src/g1_curriculum"
    files = [Path("assets/g1.py"), Path("tasks/velocity/mdp/rewards.py"), Path("tasks/velocity/mdp/curricula.py")]
    files += [Path("tasks/velocity/config/g1") / f"{name}_cfg.py" for name in (
        "env", "scene", "commands", "actions", "observations", "rewards", "terminations", "events", "curriculum")]
    for file in files:
        expected = (reference / file).read_text().replace("g1_locomotion", "g1_curriculum")
        assert ast.dump(ast.parse(expected)) == ast.dump(ast.parse((chapter / file).read_text())), file
    print(f"PASS final chapter matches reference AST for {len(files)} asset/task/config files after package rename")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_chapters()
    check_transforms()
    check_events()
    check_curriculum()
    check_terrain()
    check_reference()
    print("PASS CPU/static checks only; no runtime, GPU physics, or visualization started")
