"""用本次单次真实运行的CSV绘制控制响应，不增加仿真实验。"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


folder = Path(__file__).resolve().parent
with (folder / 'joint_response.csv').open() as stream:
    rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
time = [row['time_s'] for row in rows]
figure, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
for column, side in enumerate(('left', 'right')):
    axes[0, column].step(time, [row[f'{side}_target_rad'] for row in rows], where='pre', label='Target', linewidth=1.5)
    axes[0, column].plot(time, [row[f'{side}_q_rad'] for row in rows], label='Measured q', linewidth=1)
    axes[0, column].set(title=f'{side.capitalize()} elbow: position tracking', ylabel='Joint angle [rad]')
    axes[0, column].legend(loc='upper right')
    axes[1, column].plot(time, [row[f'{side}_effort_est_start_Nm'] for row in rows], linewidth=1,
                         label='Implicit PD estimate (start of step)')
    axes[1, column].axhline(25, color='gray', linestyle=':', linewidth=0.8)
    axes[1, column].axhline(-25, color='gray', linestyle=':', linewidth=0.8)
    axes[1, column].set(xlabel='Simulation time [s]', ylabel='Estimated effort [N m]')
    axes[1, column].legend(fontsize=8, loc='upper right')
for axis in axes.flat:
    axis.axvline(4, color='black', linestyle='--', linewidth=0.9, label='Reset')
    axis.grid(alpha=0.2)
figure.suptitle('Fixed-base G1 | Kp=40, Kd=2 | two 4 s cycles, reset at 4 s', fontsize=12)
figure.savefig(folder / 'joint_response.png', dpi=160)
plt.close(figure)
print('Saved joint_response.png from 1600-step CSV')
