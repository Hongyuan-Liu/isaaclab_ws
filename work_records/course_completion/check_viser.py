"""启动并清理本次Viser验收进程；检查HTTP和真实几何/变换消息。"""

import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

import msgspec.msgpack
import viser
import zstandard
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[2]
RECORDS = Path(__file__).resolve().parent
CONDA = "/home/liuhongyuan/miniconda3/bin/conda"


def port_open():
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", 8080)) == 0


def interrupt_simulator(parent_pid, filename):
    rows = subprocess.check_output(["ps", "-eo", "pid,ppid,comm"], text=True).splitlines()[1:]
    processes = [line.split(maxsplit=2) for line in rows]
    owned = {parent_pid}
    for _ in range(10):
        for pid, parent, _ in processes:
            if int(parent) in owned:
                owned.add(int(pid))
    targets = []
    for pid, _, name in processes:
        if int(pid) not in owned or not name.startswith("python"):
            continue
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if any(arg.decode(errors="replace").endswith(filename) for arg in argv):
            targets.append(int(pid))
    if targets:
        for pid in targets:
            os.kill(pid, signal.SIGINT)
    else:
        os.killpg(parent_pid, signal.SIGINT)


def main():
    checkpoint = json.loads((RECORDS / "checkpoints.json").read_text())["13"]["checkpoint"]
    cases = {
        "policy": ["python", "topics/13_policy_playback/g1_policy_playback/scripts/play.py", "--task", "G1PolicyPlayback-Velocity-G1", "--rl_library", "rsl_rl", "--checkpoint", checkpoint, "--num_envs", "1", "--real-time"],
        "asset": ["python", "topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py", "--num_envs", "1", "--steps", "10000"],
    }
    output = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="7", OMNI_KIT_ACCEPT_EULA="yes", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    for name, args in cases.items():
        if port_open():
            raise RuntimeError("8080已占用，拒绝干扰已有服务")
        command = [CONDA, "run", "--no-capture-output", "-n", "isaaclab-3.0", *args, "--device", "cuda:0", "--viz", "viser"]
        print(f"START {name}", flush=True)
        with (RECORDS / f"viser_{name}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            row = {"command": command}
            try:
                deadline = time.monotonic() + 150
                while not port_open():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"Viser未就绪: {name}")
                    time.sleep(0.5)
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open("http://127.0.0.1:8080", timeout=10) as response:
                    row["http_status"] = response.status
                types = Counter()
                names = set()
                packets = 0
                total_bytes = 0
                with connect("ws://127.0.0.1:8080", subprotocols=[f"viser-v{viser.__version__}"], open_timeout=10, max_size=None) as ws:
                    ws.send(msgspec.msgpack.encode({
                        "type": "ViewerCameraMessage", "wxyz": [1.0, 0.0, 0.0, 0.0],
                        "position": [4.0, -4.0, 3.0], "fov": 0.8, "near": 0.1, "far": 1000.0,
                        "image_height": 720, "image_width": 1280, "look_at": [0.0, 0.0, 0.8],
                        "up_direction": [0.0, 0.0, 1.0],
                    }))
                    for _ in range(30):
                        raw = ws.recv(timeout=30)
                        if not isinstance(raw, bytes):
                            continue
                        compressed_size = int.from_bytes(raw[8:16], "little")
                        payload = zstandard.ZstdDecompressor().decompress(raw[16:16 + compressed_size])
                        messages = msgspec.msgpack.decode(payload)["messages"]
                        packets += 1
                        total_bytes += len(raw)
                        for message in messages:
                            types[message["type"]] += 1
                            if isinstance(message.get("name"), str):
                                names.add(message["name"])
                        row.update(packets=packets, bytes=total_bytes, message_types=dict(types), scene_names=sorted(names))
                        if packets >= (3 if name == "policy" else 1) and any("Mesh" in kind or "Glb" in kind for kind in types):
                            break
                row.update(packets=packets, bytes=total_bytes, message_types=dict(types), scene_names=sorted(names))
                assert row["http_status"] == 200 and packets >= 1
                assert any("Mesh" in kind or "Glb" in kind for kind in types), "未收到几何消息"
            finally:
                if name != "asset":
                    interrupt_simulator(process.pid, args[1])
                try:
                    row["exit_code_after_requested_interrupt"] = process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    row["forced_cleanup"] = True
                row["port_released"] = not port_open()
                output[name] = row
                (RECORDS / "viser.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
            assert row["port_released"]
            print(f"END {name}: HTTP={row.get('http_status')}, packets={row.get('packets')}, released={row['port_released']}", flush=True)


if __name__ == "__main__":
    main()
