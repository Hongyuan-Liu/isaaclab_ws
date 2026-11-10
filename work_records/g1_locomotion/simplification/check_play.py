"""仅用于验收：启动官方命令，检查网页、G1 模型几何、持续步进与中断退出。"""

import asyncio
import json
from collections import Counter
from importlib.metadata import version
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

import msgspec
from websockets.asyncio.client import connect
import zstandard


async def check_scene():
    types = Counter()
    names = set()
    first_updates = {}
    moved_nodes = set()
    batch_sizes = set()
    world_spread_batches = 0
    reset_sent_at = None
    async with connect('ws://127.0.0.1:8081', subprotocols=[f'viser-v{version("viser")}'],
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
            try:
                packet = await asyncio.wait_for(ws.recv(), timeout=5)
            except TimeoutError:
                print('Diagnostic message types:', dict(types), 'names:', sorted(names)[:30], flush=True)
                continue
            size = int.from_bytes(packet[8:16], 'little')
            decoded = msgspec.msgpack.decode(zstandard.ZstdDecompressor().decompress(packet[16:16 + size]))
            # 二进制数组独立于元数据，比较实际位姿载荷而非占位索引。
            binary_buffers = []
            offset = 16 + size
            for length in decoded['binaryBufferLengths']:
                offset = (offset + 7) // 8 * 8
                binary_buffers.append(packet[offset:offset + length])
                offset += length
            for message in decoded['messages']:
                types[message['type']] += 1
                if (message['type'] == 'GuiButtonMessage' and message.get('props', {}).get('label') == 'Reset Episode'
                        and reset_sent_at is None):
                    await ws.send(msgspec.msgpack.encode({'type': 'GuiUpdateMessage', 'uuid': message['uuid'], 'updates': {'value': True}}))
                    reset_sent_at = time.monotonic()
                    print('Actual Viser Reset Episode button clicked over WebSocket.', flush=True)
                if message['type'] in ('BatchedMeshesMessage', 'BatchedGlbMessage'):
                    position_buffer = message.get('props', {}).get('batched_positions')
                    if isinstance(position_buffer, dict) and '__binary_index' in position_buffer:
                        size_bytes = decoded['binaryBufferLengths'][position_buffer['__binary_index']]
                        # Viser协议位置为float32，每个实例三个分量。
                        assert position_buffer['dtype'].endswith('f4')
                        instances = size_bytes // 12
                        batch_sizes.add(instances)
                        if instances >= 4:
                            values = struct.unpack('<' + str(instances * 3) + 'f',
                                                   binary_buffers[position_buffer['__binary_index']])
                            if (max(values[0::3]) - min(values[0::3]) > 1.5
                                    and max(values[1::3]) - min(values[1::3]) > 1.5):
                                world_spread_batches += 1
                if 'name' in message:
                    names.add(message['name'])
                if message['type'] == 'SceneNodeUpdateMessage' and message['name'].startswith('/model/shapes/'):
                    # 排除颜色/可见性变化，只比较同一形状的位姿更新。
                    pose = {key: value for key, value in message['updates'].items()
                            if key in ('batched_positions', 'batched_wxyzs', 'positions', 'wxyz', 'position')}
                    if pose:
                        actual_pose = {key: (binary_buffers[value['__binary_index']]
                                             if isinstance(value, dict) and '__binary_index' in value else value)
                                       for key, value in pose.items()}
                        encoded = msgspec.msgpack.encode(actual_pose)
                        name = message['name']
                        if name in first_updates and first_updates[name] != encoded:
                            moved_nodes.add(name)
                        first_updates.setdefault(name, encoded)
            # 地面只有一张平面；要求至少 20 个独立网格节点，防止只收到地面。
            model_meshes = [name for name in names if name.startswith('/model/shapes/shape_')]
            if (len(model_meshes) >= 20
                    and types['BatchedMeshesMessage'] + types['BatchedGlbMessage'] >= 20
                    and len(moved_nodes) >= 2 and world_spread_batches > 0
                    and reset_sent_at is not None and time.monotonic() - reset_sent_at > 1.0):
                print('WebSocket G1 scene message types:', dict(types), 'instance batch sizes:', sorted(batch_sizes), 'world-spread batches:', world_spread_batches, flush=True)
                print('Model mesh nodes:', len(model_meshes), 'changed pose nodes:', sorted(moved_nodes)[:8], flush=True)
                return
    raise AssertionError(f'G1 geometry/state updates not received: {dict(types)}, {sorted(names)[:30]}')


with socket.socket() as probe:
    assert probe.connect_ex(('127.0.0.1', 8081)) != 0, 'Port 8081 is already in use'

checkpoint = next(Path('pro/g1_locomotion/logs/rsl_rl/g1_velocity').glob('*_upstream_baseline/model_9.pt'))
command = [sys.executable, 'pro/g1_locomotion/scripts/play.py',
           '--rl_library', 'rsl_rl', '--task', 'G1Locomotion-Velocity-Flat-G1',
           '--checkpoint', str(checkpoint.resolve()), '--device', 'cuda:0', '--num_envs', '4',
           '--viz', 'viser', 'env.sim.visualizer_cfgs.port=8081']
env = dict(os.environ, CUDA_VISIBLE_DEVICES='6', OMNI_KIT_ACCEPT_EULA='yes',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
log = Path('work_records/g1_locomotion/simplification/play.log')
with log.open('w') as output:
    process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 90
        while True:
            assert process.poll() is None, f'Exited before HTTP ready: {process.returncode}'
            try:
                with urllib.request.urlopen('http://127.0.0.1:8081', timeout=1) as response:
                    assert response.status == 200
                    assert b'<html' in response.read().lower()
                print('Viser HTTP 200 and HTML: passed', flush=True)
                break
            except (urllib.error.URLError, TimeoutError):
                assert time.monotonic() < deadline, 'HTTP startup timed out'
                time.sleep(0.5)
        asyncio.run(check_scene())
        deadline = time.monotonic() + 40
        while 'Loading model checkpoint from:' not in log.read_text():
            assert process.poll() is None, 'Playback exited before checkpoint load'
            assert time.monotonic() < deadline, 'Checkpoint load phase timed out'
            time.sleep(0.5)
        print('Official playback geometry and movement with Viser: passed', flush=True)
        assert process.poll() is None, 'Interactive command exited without stop signal'
        print('Playback remains active until manual stop: passed', flush=True)
        os.killpg(process.pid, signal.SIGINT)
        return_code = process.wait(timeout=20)
        assert return_code == 0, return_code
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
    assert probe.connect_ex(('127.0.0.1', 8081)) != 0, 'Viser port was not released'
print('Viser port released: passed', flush=True)
