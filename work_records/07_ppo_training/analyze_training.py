"""读取实际300轮训练事件，核对有限性并生成可复查的学习曲线。"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


record_dir = Path('work_records/07_ppo_training')
log_text = (record_dir / 'standing_300.log').read_text()
result = [json.loads(line.removeprefix('[RESULT] ')) for line in log_text.splitlines()
          if line.startswith('[RESULT] ')][0]
assert result['completed_iterations'] == 300 and result['last_iteration'] == 299 and result['actor_changed']
checkpoint = torch.load(result['checkpoint'], map_location='cpu', weights_only=False)
assert checkpoint['iter'] == 299
for key in ('actor_state_dict', 'critic_state_dict'):
    assert all(torch.isfinite(value).all() for value in checkpoint[key].values())
events = EventAccumulator(result['log_dir'], size_guidance={'scalars': 0}).Reload()
for tag in ('Loss/value', 'Loss/surrogate', 'Loss/learning_rate', 'Policy/mean_std'):
    scalars = events.Scalars(tag)
    assert len(scalars) == 300 and all(torch.isfinite(torch.tensor(item.value)) for item in scalars)
summary = {'result': result, 'transitions': 128 * 24 * 300, 'metrics': {}}
figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for axis, tag, label, factor in zip(axes, ('Train/mean_reward', 'Train/mean_episode_length'),
                                   ('Episode return', 'Episode duration (s)'), (1.0, 0.02)):
    points = events.Scalars(tag)
    values = [point.value * factor for point in points]
    assert all(torch.isfinite(torch.tensor(value)) for value in values)
    summary['metrics'][tag] = {'first_20_mean': sum(values[:20]) / 20, 'last_20_mean': sum(values[-20:]) / 20}
    smooth = [sum(values[max(0, i - 19):i + 1]) / len(values[max(0, i - 19):i + 1]) for i in range(len(values))]
    axis.plot([p.step for p in points], values, alpha=0.25, label='Logged')
    axis.plot([p.step for p in points], smooth, label='20-iteration mean')
    axis.set(xlabel='Learning iteration (0-based)', ylabel=label)
    axis.grid(alpha=0.2)
    axis.legend()
figure.tight_layout()
figure.savefig(record_dir / 'learning_curve.png', dpi=160)
plt.close(figure)
(record_dir / 'learning_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
with (record_dir / 'learning_scalars.csv').open('w') as stream:
    writer = csv.writer(stream)
    writer.writerow(['tag', 'iteration', 'value'])
    for tag in ('Train/mean_reward', 'Train/mean_episode_length', 'Loss/value', 'Loss/surrogate', 'Loss/learning_rate'):
        writer.writerows((tag, point.step, point.value) for point in events.Scalars(tag))
print(json.dumps(summary, indent=2))
