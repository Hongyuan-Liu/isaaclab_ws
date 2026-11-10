"""回归：信号回调只设置退出请求，主循环安全位置才抛出中断。"""
import runpy
from types import SimpleNamespace

module=runpy.run_path('topics/10_task_development/g1_height_tracking/scripts/evaluate.py')
assert 'request_stop' in module, '缺少避免在第三方析构时抛出KeyboardInterrupt的延迟退出处理'
run_controller=module['run_controller']
request_stop=module['request_stop']
request_stop(2,None)  # 回调自身不得抛KeyboardInterrupt。
assert run_controller.__globals__['STOP_REQUESTED'] is True
class Wrapped:
 def get_observations(self): return {}
 def step(self,*args): raise AssertionError('退出请求后不应再推进物理')
env=SimpleNamespace(num_envs=1,device='cpu',step_dt=.02,max_episode_length=500,
                    reset=lambda seed:None,sim=SimpleNamespace(is_running=lambda:True))
try:
 run_controller(env,Wrapped(),None,'pd',SimpleNamespace(seed=1,episodes=1,play=True,steps=None))
except KeyboardInterrupt:
 print('PASS 回调只记录请求，主循环在推进前安全退出')
else:
 raise AssertionError('请求退出后继续运行')
