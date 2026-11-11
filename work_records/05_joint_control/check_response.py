"""核对真实关节实验日志：目标改变后，关节通过物理运动接近新目标。"""

import argparse
import math
import re
from pathlib import Path


def check_response(log_path):
    text = log_path.read_text()
    number = r"([-+0-9.eE]+)"
    change = re.search(
        rf"\[TARGET\] time_s={number} old_rad={number} new_rad={number} actual_before_rad={number}", text
    )
    assert change, "没有改变关节目标，也没有记录改变前的实际角度"
    change_time, old, target, before = map(float, change.groups())
    assert change_time > 0, "应先保持初始目标，再改变目标"
    assert abs(target - old) > 0.05, "目标变化过小，不能观察明确的响应"
    initial_error = abs(target - before)
    assert initial_error > 0.05, "修改目标不应直接把关节状态改到新目标"

    result = re.search(
        rf"\[RESULT\] completed_steps=(\d+) simulated_seconds={number} target_rad={number} "
        rf"actual_rad={number} max_error_rad={number}", text
    )
    assert result, "实验没有完整结束"
    steps = int(result.group(1))
    seconds, final_target, actual, max_error = map(float, result.groups()[1:])
    assert all(math.isfinite(x) for x in (old, target, before, seconds, actual, max_error))
    assert math.isclose(seconds, steps * 0.005, abs_tol=1e-5)
    assert math.isclose(final_target, target, abs_tol=1e-5)
    assert abs(actual - target) < initial_error * 0.5, "实际角度没有明显接近新目标"
    assert max_error < 0.05, "至少一个环境的最终角度误差过大"
    states = re.findall(rf"\[STATE\] time_s={number} target_rad={number} actual_rad={number}", text)
    assert len(states) >= 3, "缺少运行过程中的角度读数"
    first_after = next(float(q) for t, _, q in states if float(t) > change_time)
    assert abs(first_after - target) > 0.03, "目标改变后关节疑似被直接写到目标角，而非通过PD运动"
    assert abs(first_after - before) < initial_error * 0.5, "第一步应只出现部分响应"
    assert any(float(t) > change_time and abs(float(q) - before) > 0.02 for t, _, q in states)
    print(f"PASS: 目标{old:.3f}→{target:.3f} rad，最终实际角度{actual:.4f} rad，最大误差{max_error:.4f} rad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    check_response(args.log)
