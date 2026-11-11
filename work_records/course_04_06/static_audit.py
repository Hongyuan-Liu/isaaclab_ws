"""专题04—06的无GPU静态审计；不安装包、不启动仿真。"""

import ast
import hashlib
import json
import re
import runpy
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import unquote

import gymnasium as gym

from isaaclab.sensors.ray_caster.patterns.patterns import grid_pattern
from isaaclab.utils.string import resolve_matching_names_values

from cartpole_project.tasks.balance.config.cartpole.env_cfg import BalanceEnvCfg
from g1_asset_basics.assets.g1 import G1_CFG as ASSET_CFG
from g1_asset_basics.assets.g1 import JOINT_NAMES
from g1_asset_basics.scene_cfg import RobotSceneCfg as AssetSceneCfg
from g1_scene_basics.assets.g1 import G1_CFG as SCENE_ASSET_CFG
from g1_scene_basics.scene_cfg import RobotSceneCfg as SensorSceneCfg

ROOT = Path(__file__).resolve().parents[2]
RECORD_DIR = Path(__file__).resolve().parent
TOPIC_DIRS = [ROOT / "topics" / name for name in (
    "04_project_basics", "05_robot_assets", "06_scene_sensors",
)]


def main():
    result = {}
    python_files = [path for topic in TOPIC_DIRS for path in topic.rglob("*.py")]
    for path in python_files:
        source = path.read_text()
        compile(source, str(path), "exec")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert not any(isinstance(child, (ast.Import, ast.ImportFrom)) for child in ast.walk(node)), path
    result["python_syntax_and_no_function_local_imports"] = len(python_files)

    cfg = BalanceEnvCfg()
    cfg.validate()
    spec = gym.spec("CartpoleProject-Balance-Cartpole")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert type(cfg.sim.physics.default).__name__ == "PhysxCfg"
    assert cfg.sim.dt == 1 / 120 and cfg.decimation == 2
    result["cartpole_registration_and_config"] = spec.id
    registration_checks = 0
    for topic in TOPIC_DIRS:
        for path in topic.glob("*/tests/test_registration.py"):
            namespace = runpy.run_path(str(path))
            namespace["test_task_registrations"]()
            registration_checks += 1
    result["generated_registration_assertions"] = registration_checks

    for cls in (AssetSceneCfg, SensorSceneCfg):
        scene = cls(num_envs=4, env_spacing=3.0)
        scene.validate()
    sensor_cfg = SensorSceneCfg(num_envs=4, env_spacing=3.0)
    assert not sensor_cfg.lazy_sensor_update
    assert sensor_cfg.contact_forces.history_length == 3
    assert sensor_cfg.contact_forces.force_threshold == 1.0
    assert sensor_cfg.contact_forces.update_period == 0.005
    assert sensor_cfg.height_scanner.update_period == 0.02
    starts, directions = grid_pattern(sensor_cfg.height_scanner.pattern_cfg, device="cpu")
    assert starts.shape == directions.shape == (187, 3)
    result["scene_configs_and_cpu_grid_pattern"] = {"rays": 187, "history": 3}

    assert len(JOINT_NAMES) == len(set(JOINT_NAMES)) == 29
    groups = []
    covered = []
    for name, actuator in ASSET_CFG.actuators.items():
        matches = [joint for joint in JOINT_NAMES if any(re.fullmatch(expr, joint) for expr in actuator.joint_names_expr)]
        for value in (actuator.stiffness, actuator.damping):
            if isinstance(value, dict):
                resolve_matching_names_values(value, matches)
        groups.append((name, len(matches)))
        covered.extend(matches)
    assert len(covered) == len(set(covered)) == 29
    assert set(covered) == set(JOINT_NAMES)
    result["actuator_groups_disjoint_and_complete"] = groups

    assert ASSET_CFG.spawn.usd_path != SCENE_ASSET_CFG.spawn.usd_path
    hash_count = 0
    for asset in (ASSET_CFG, SCENE_ASSET_CFG):
        model_dir = Path(asset.spawn.usd_path).parent
        manifest = json.loads((model_dir / "manifest.json").read_text())
        assert set(JOINT_NAMES) == {joint["name"] for joint in manifest["joints"]}
        for relative, expected in manifest["files"].items():
            payload = (model_dir / relative).read_bytes()
            assert len(payload) == expected["bytes"]
            assert hashlib.sha256(payload).hexdigest() == expected["sha256"]
            hash_count += 1
    result["model_files_size_and_sha256"] = hash_count

    source_count = 0
    for topic in TOPIC_DIRS:
        for path in topic.glob("*/pyproject.toml"):
            metadata = tomllib.loads(path.read_text())
            for source in metadata["tool"]["uv"]["sources"].values():
                if "path" in source:
                    assert (path.parent / source["path"]).is_dir(), (path, source)
                    source_count += 1
        for path in topic.glob("*/.gitattributes"):
            assert "filter=lfs" not in path.read_text()
    result["uv_source_paths_exist"] = source_count

    documents = [path for topic in TOPIC_DIRS for path in topic.glob("docs/*.md")]
    documents.extend(path for topic in TOPIC_DIRS for path in topic.glob("*/README.md"))
    links = 0
    shell_blocks = 0
    for path in documents:
        source = path.read_text()
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", source):
            if "://" in target or target.startswith("#"):
                continue
            target = unquote(target.split("#")[0])
            assert (path.parent / target).exists(), (path, target)
            links += 1
        for block in re.findall(r"```bash\n(.*?)```", source, flags=re.DOTALL):
            subprocess.run(["bash", "-n"], input=block, text=True, check=True)
            shell_blocks += 1
    result["documents_checked"] = len(documents)
    result["local_links_exist"] = links
    result["bash_blocks_parse"] = shell_blocks
    (RECORD_DIR / "static_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
