"""写出部署配置 <run>/exported/deploy.yaml；不启动仿真。

用法：python projects/robot_learning/scripts/export_deploy.py --checkpoint <run>/model_N.pt
"""

import argparse
from pathlib import Path

import yaml

from robot_learning.deploy import build_deploy_config, check_against_snapshot
from robot_learning.tasks.velocity.config.g1_rough.env_cfg import G1RoughEnvCfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="训练 run 中的 model_N.pt")
    run_dir = parser.parse_args().checkpoint.resolve().parent

    env_cfg = G1RoughEnvCfg()
    with open(run_dir / "params" / "env.yaml") as f:
        check_against_snapshot(env_cfg, yaml.unsafe_load(f))  # 快照含 Python 元组标签，需 unsafe_load
    deploy = build_deploy_config(env_cfg)

    out = run_dir / "exported" / "deploy.yaml"
    out.parent.mkdir(exist_ok=True)
    out.write_text(yaml.safe_dump(deploy, sort_keys=False, allow_unicode=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
