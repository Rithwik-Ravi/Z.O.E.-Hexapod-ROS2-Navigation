"""NumPy MLP and optional ONNX Runtime inference runners matching SpdrBot export.py."""

from typing import List, Optional, Tuple
import numpy as np


class NumpyMLPRunner:
    """
    Pure-NumPy policy runner matching `SpdrBot-main/scripts/rsl_rl/export.py`.

    Normalization formula (verified against `reference_rollout.npz`):
        norm_obs = (obs - obs_mean) / (np.sqrt(obs_var) + eps)
    Weights: uppercase `W0..Wk`, `b0..bk`, hidden activation `elu`.
    """

    def __init__(
        self,
        npz_path: str,
        expected_obs_dim: int = 63,
        expected_act_dim: int = 18,
        action_clip: Optional[Tuple[float, float]] = None,
    ):
        data = np.load(npz_path, allow_pickle=False)
        self.files = list(data.files)
        self.action_clip = action_clip

        required_stats = ('obs_mean', 'obs_var', 'eps')
        for key in required_stats:
            if key not in data:
                raise ValueError(f"Missing required key '{key}' in {npz_path}: {self.files}")

        self.obs_mean = data['obs_mean'].astype(np.float32).reshape(-1)
        self.obs_var = data['obs_var'].astype(np.float32).reshape(-1)
        self.eps = float(data['eps'])
        self.obs_std = np.sqrt(self.obs_var).astype(np.float32)

        if self.obs_mean.shape != (expected_obs_dim,) or self.obs_var.shape != (expected_obs_dim,):
            raise ValueError(
                f'Normalizer dim mismatch: expected ({expected_obs_dim},), '
                f'got mean={self.obs_mean.shape}, var={self.obs_var.shape}'
            )

        activation = str(data['activation']) if 'activation' in data else 'elu'
        if activation.lower() != 'elu':
            raise ValueError(f'Unsupported MLP activation: {activation}')
        self.activation = activation.lower()

        self.layers: List[Tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f'W{idx}' in data and f'b{idx}' in data:
            w = data[f'W{idx}'].astype(np.float32)
            b = data[f'b{idx}'].astype(np.float32)
            self.layers.append((w, b))
            idx += 1

        if not self.layers:
            raise ValueError(f'No weight tensors (W0/b0...) found in {npz_path}: {self.files}')
        if self.layers[0][0].shape[0] != expected_obs_dim:
            raise ValueError(
                f'Input weight W0 row dim {self.layers[0][0].shape[0]} != {expected_obs_dim}'
            )
        if self.layers[-1][0].shape[1] != expected_act_dim:
            raise ValueError(
                f'Output weight W{len(self.layers) - 1} col dim '
                f'{self.layers[-1][0].shape[1]} != {expected_act_dim}'
            )

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Run forward pass on a `(63,)` or `(N, 63)` observation array."""
        obs_f = np.asarray(obs, dtype=np.float32)
        if obs_f.ndim not in (1, 2) or obs_f.shape[-1] != self.obs_mean.shape[0]:
            raise ValueError(f'Expected observation last dim {self.obs_mean.shape[0]}, got {obs_f.shape}')

        x = (obs_f - self.obs_mean) / (self.obs_std + self.eps)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.clip(x, -20.0, 20.0)))

        if self.action_clip is not None:
            x = np.clip(x, self.action_clip[0], self.action_clip[1])
        return x.astype(np.float32)


class OnnxPolicyRunner:
    """Optional ONNX Runtime runner for `policy.onnx` (includes baked normalizer)."""

    def __init__(
        self,
        onnx_path: str,
        expected_obs_dim: int = 63,
        expected_act_dim: int = 18,
        action_clip: Optional[Tuple[float, float]] = None,
    ):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                'onnxruntime is not installed in this Python environment; use NumpyMLPRunner instead.'
            ) from exc

        self.expected_obs_dim = expected_obs_dim
        self.expected_act_dim = expected_act_dim
        self.action_clip = action_clip
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Run ONNX inference on `(63,)` or `(N, 63)` observation array."""
        obs_f = np.asarray(obs, dtype=np.float32)
        squeeze = obs_f.ndim == 1
        if squeeze:
            obs_f = obs_f[None, :]
        if obs_f.shape[1] != self.expected_obs_dim:
            raise ValueError(f'Expected obs dim {self.expected_obs_dim}, got {obs_f.shape}')

        out = self.session.run([self.output_name], {self.input_name: obs_f})[0]
        out = np.asarray(out, dtype=np.float32)
        if out.shape[1] != self.expected_act_dim:
            raise ValueError(f'Expected action dim {self.expected_act_dim}, got {out.shape}')
        if self.action_clip is not None:
            out = np.clip(out, self.action_clip[0], self.action_clip[1])
        return out[0] if squeeze else out

