"""仅用于验收：启动官方命令，检查网页与场景消息，然后等待有限步退出。"""

import asyncio
from collections import Counter
from importlib.metadata import version
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

import msgspec
from websockets.asyncio.client import connect
import zstandard


async def check_scene():
    types = Counter()
    names = set()
    async with connect('ws://127.0.0.1:8080', subprotocols=[f'viser-v{version("viser")}'],
                       max_size=64 * 1024 * 1024) as ws:
        # Viser 在收到浏览器的第一条相机消息后才把它计入已连接客户端。
        await ws.send(msgspec.msgpack.encode({
            'type': 'ViewerCameraMessage', 'wxyz': (1.0, 0.0, 0.0, 0.0),
            'position': (8.0, 0.0, 5.0), 'look_at': (0.0, 0.0, 0.0),
            'up_direction': (0.0, 0.0, 1.0), 'fov': 0.8, 'near': 0.01,
            'far': 1000.0, 'image_height': 600, 'image_width': 800,
        }))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            packet = await asyncio.wait_for(ws.recv(), timeout=10)
            size = int.from_bytes(packet[8:16], 'little')
            decoded = msgspec.msgpack.decode(zstandard.ZstdDecompressor().decompress(packet[16:16 + size]))
            for message in decoded['messages']:
                types[message['type']] += 1
                if 'name' in message:
                    names.add(message['name'])
            # 官方 Newton/Viser 显示器用 /model/shapes 名称，不保留 USD 的 /Robot 路径。
            if (any(name.startswith('/model/shapes/') for name in names)
                    and types['BatchedMeshesMessage'] > 0 and types['SceneNodeUpdateMessage'] > 0):
                print('WebSocket scene message types:', dict(types), flush=True)
                print('Model shape nodes:', sorted(name for name in names if name.startswith('/model/shapes/'))[:8], flush=True)
                return
    raise AssertionError(f'Model geometry or pose updates not received: {dict(types)}')


with socket.socket() as probe:
    assert probe.connect_ex(('127.0.0.1', 8080)) != 0, 'Port 8080 is already in use'

command = ['isaaclab', 'random_agent', '--task', 'CartpoleBasics-Balance-Cartpole',
           '--device', 'cuda:0', '--num_envs', '4',
           '--viz', 'viser', 'physics=isaacsim_physx']
env = dict(os.environ, CUDA_VISIBLE_DEVICES='6', OMNI_KIT_ACCEPT_EULA='yes',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
log = Path('work_records/01_project/audit_viser.log')
with log.open('w') as output:
    process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 90
        while True:
            assert process.poll() is None, f'Exited before HTTP ready: {process.returncode}'
            try:
                with urllib.request.urlopen('http://127.0.0.1:8080', timeout=1) as response:
                    assert response.status == 200
                    assert b'<html' in response.read().lower()
                print('Viser HTTP 200 and HTML: passed', flush=True)
                break
            except (urllib.error.URLError, TimeoutError):
                assert time.monotonic() < deadline, 'HTTP startup timed out'
                time.sleep(0.5)
        asyncio.run(check_scene())
        time.sleep(2)
        assert process.poll() is None, 'Interactive command exited without stop signal'
        print('Interactive mode remains running without --max_steps: passed', flush=True)
        os.killpg(process.pid, signal.SIGINT)
        return_code = process.wait(timeout=20)
        assert return_code in (0, 130, -2), return_code
        print(f'Interactive SIGINT stop return code: {return_code}', flush=True)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

with socket.socket() as probe:
    assert probe.connect_ex(('127.0.0.1', 8080)) != 0, 'Viser port was not released'
print('Viser port released: passed', flush=True)
