"""检查500轮PPO事件的有限性，并生成训练趋势诊断图。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

records=Path('work_records/10_task_development')
trained=json.loads((records/'trained_result.json').read_text())
events=EventAccumulator(trained['log_dir'],size_guidance={'scalars':0}).Reload()
for tag in ('Loss/value','Loss/surrogate','Loss/learning_rate','Policy/mean_std'):
 values=events.Scalars(tag)
 assert len(values)==500 and all(torch.isfinite(torch.tensor(item.value)) for item in values)
model=torch.load(trained['checkpoint'],map_location='cpu',weights_only=False)
for name in ('actor_state_dict','critic_state_dict'):
 assert all(torch.isfinite(value).all() for value in model[name].values())
summary={}
fig,axes=plt.subplots(1,2,figsize=(9,3.4))
for axis,tag,title,scale in zip(axes,('Train/mean_reward','Train/mean_episode_length'),
                              ('Episode return','Episode duration (s)'),(1,.02)):
 points=events.Scalars(tag);v=[item.value*scale for item in points]
 summary[tag]={'first20':sum(v[:20])/20,'last20':sum(v[-20:])/20}
 axis.plot([item.step for item in points],v)
 axis.set(xlabel='Iteration',ylabel=title);axis.grid(alpha=.2)
fig.tight_layout();fig.savefig(records/'learning_curve.png',dpi=160);plt.close(fig)
(records/'learning_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
