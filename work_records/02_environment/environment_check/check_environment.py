"""归档验证工具：只读取版本与安装路径，不导入仿真运行时或访问GPU。"""

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse

WORKSPACE = Path(__file__).resolve().parents[3]
EXPECTED_VERSIONS = {
    "isaacsim": "6.2.0.0",
    "isaaclab": "28.0.0",
    "isaaclab-physx": "8.0.0",
    "isaaclab-rl": "1.5.1",
    "torch": "2.11.0+cu130",
    "torchvision": "0.26.0+cu130",
    "rsl-rl-lib": "5.5.1",
}
EDITABLE_SOURCES = {
    "isaaclab": "isaaclab",
    "isaaclab-physx": "isaaclab_physx",
    "isaaclab-rl": "isaaclab_rl",
}
FRAMEWORK_COMMIT = "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4"


def main():
    failures = 0

    def report(label, valid, detail):
        nonlocal failures
        failures += not valid
        print(f"[{'PASS' if valid else 'FAIL'}] {label}: {detail}")

    # 先确认当前解释器，再读取该解释器能发现的包元数据。
    print(f"Python路径: {sys.executable}")
    report("Python版本", sys.version_info[:2] == (3, 12), sys.version.split()[0])
    report("环境名", Path(sys.prefix).name == "isaaclab-3.0", sys.prefix)
    for name, expected in EXPECTED_VERSIONS.items():
        try:
            package = distribution(name)
        except PackageNotFoundError:
            report(name, False, "当前Python未发现此包")
            continue
        report(name, package.version == expected, f"{package.version}，期望{expected}")
        if name not in EDITABLE_SOURCES:
            continue

        # 可编辑安装记录实际源码目录；与当前克隆位置比较，识别旧路径。
        info = json.loads(package.read_text("direct_url.json") or "{}")
        url = urlparse(info.get("url", ""))
        source = Path(unquote(url.path)).resolve() if url.scheme == "file" else None
        expected_source = WORKSPACE / "IsaacLab/source" / EDITABLE_SOURCES[name]
        valid = (
            info.get("dir_info", {}).get("editable", False)
            and source == expected_source.resolve()
        )
        report(f"{name}源码", valid, str(source) if source else "未记录本地源码")

    result = subprocess.run(
        ["git", "-C", str(WORKSPACE / "IsaacLab"), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    report(
        "框架提交",
        result.returncode == 0 and result.stdout.strip() == FRAMEWORK_COMMIT,
        result.stdout.strip() or result.stderr.strip(),
    )
    print(
        f"元数据检查{'通过' if failures == 0 else '未通过'}，失败项: {failures}。此结果不包含GPU或物理验证。"
    )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
