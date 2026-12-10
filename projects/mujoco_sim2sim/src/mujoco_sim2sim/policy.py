"""ONNX 策略推理（robot_learning play 导出的 exported/policy.onnx）。"""

from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxPolicy:
    def __init__(self, path: Path, obs_dim: int):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        if inp.shape[-1] != obs_dim:
            raise ValueError(f"policy expects {inp.shape[-1]}, deploy gives {obs_dim}")
        self.input_name = inp.name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: obs.astype(np.float32)[None]})[0]
        return out[0].astype(np.float64)
