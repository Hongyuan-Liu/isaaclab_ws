"""测试共用：夹具路径与部署配置。"""

from pathlib import Path

from mujoco_sim2sim.deploy import load_deploy

DATA = Path(__file__).resolve().parent / "data"
DEPLOY = load_deploy(DATA / "deploy_sample.yaml")
