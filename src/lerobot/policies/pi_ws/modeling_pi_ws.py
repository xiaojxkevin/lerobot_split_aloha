import json
import logging
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from torch import Tensor

from lerobot.optim.optimizers import OptimizerParams
from lerobot.piperx import LEGACY_GRIPPER_PER_METER
from lerobot.policies.chunk import ChunkPolicySpec, ExecutionMode
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.robots.bi_piperx_follower.config_bi_piperx_follower import ACTION_KEYS
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.import_utils import _openpi_client_available, _websockets_available

from .configuration_pi_ws import PiWSConfig

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

    from .piperx_tcp import PairedTCP


class PiWSPolicy(PreTrainedPolicy):
    """Stateless D4RT requests with rollout-owned training-time RTC scheduling."""

    name = "pi_ws"
    config_class = PiWSConfig

    def __init__(self, config: PiWSConfig) -> None:
        super().__init__(config)
        self.config = config
        self._connection: ClientConnection | None = None
        self._camera_map: dict[str, str] = {}
        self._action_queue: deque[Tensor] = deque()
        self._trace_path: Path | None = None
        self._trace_step = 0
        self.last_trace: dict[str, Any] | None = None
        self.replay = False
        self._paired: PairedTCP | None = None
        self._ik_path: Path | None = None
        self._held = False

    def prepare_ik(self, fps: float, speed: float, acceleration: float) -> None:
        from .piperx_tcp import PairedTCP, PiperIK

        if self._paired is None:
            self._paired = PairedTCP(PiperIK(), fps, speed, acceleration, self.config.n_action_steps)

    def start_episode_trace(self, root: Path, index: int) -> None:
        self.reset()
        self._trace_step = 0
        self._ik_path = self._trace_path = None
        path = Path(root) / self.config.yawgain_variant / f"episode_{index:06d}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
            ik_path = path.with_suffix(".ik.jsonl")
            ik_path.write_text("", encoding="utf-8")
            self._ik_path = ik_path
            self._trace_path = path
        except OSError:
            logging.getLogger(__name__).exception("Could not create %s trace", self.config.yawgain_variant)

    def _log_query(self, trace: dict[str, Any]) -> None:
        self.last_trace = trace
        logger = logging.getLogger(__name__)
        logger.info(
            "%s frame %d | %.0f ms | %s", self.config.yawgain_variant.upper(), trace["step"], trace["total_ms"],
            (trace.get("subtask") or {}).get("text", "subtask unavailable"),
        )
        if self._trace_path is not None:
            try:
                with self._trace_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(trace, ensure_ascii=False) + "\n")
            except OSError:
                self._trace_path = None
                logger.exception("Could not write %s trace", self.config.yawgain_variant)

    def set_joint_limits(
        self, bounds: list[list[tuple[float, float]]], widths: tuple[float, float] = (0.1, 0.1)
    ) -> None:
        if self._paired is None:
            raise RuntimeError("Call prepare_ik before binding follower limits")
        self._paired.set_limits(np.asarray(bounds), widths)

    def _validate_metadata(self, metadata: Any) -> dict[str, str]:
        if not isinstance(metadata, dict):
            raise ValueError("Expected D4RT server metadata.")
        metadata = metadata.get("metadata", metadata)
        if not isinstance(metadata, dict):
            raise ValueError("Expected D4RT server metadata.")
        tcp = bool(self.config.yawgain_variant)
        for key, value in {
            "action_dim": 16 if tcp else len(ACTION_KEYS),
            "action_horizon": self.config.chunk_size,
            "gripper_unit": "meter" if tcp else "radian",
        }.items():
            if metadata.get(key) != value:
                raise ValueError(f"D4RT metadata {key}={metadata.get(key)!r}; expected {value!r}.")
        if not tcp and metadata.get("action_space") not in (
            "absolute",
            "absolute joint positions (delta-trained, unnormalized on the server)",
        ):
            raise ValueError("D4RT server must return absolute joint position targets.")
        if self.config.rtc_training_max_delay:
            delay = metadata.get("rtc_max_delay")
            if (
                metadata.get("backend", "native") != "native"
                or metadata.get("rtc_enabled") is not True
                or type(delay) is not int
                or not self.config.rtc_training_max_delay <= delay < self.config.chunk_size
            ):
                raise ValueError("D4RT server RTC metadata does not cover rtc_training_max_delay.")
        cameras = metadata.get("required_cameras", metadata.get("camera_names"))
        if self.config.yawgain_variant:
            expected = {
                "policy_config": f"pi05_{self.config.yawgain_variant}",
                "model_action_frame": "delta_state_fk" if self.config.e031 else "absolute",
                "model_action_space": "ee_tcp16", "state_space": "joint14", "model_horizon": 50,
                "action_space": "absolute_tcp16", "tcp_frame": "arm_base_to_tcp_z129.5mm_rz90",
                "state_gripper_per_meter": LEGACY_GRIPPER_PER_METER, "ik_backend": "client_curobo",
                "action_names": [f"{side}_{key}" for side in ("left", "right")
                                 for key in ("x", "y", "z", "qw", "qx", "qy", "qz", "width")],
                "required_cameras": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
                "rtc_enabled": False, "requires_joint_limits": False,
            }
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise ValueError(f"Unexpected PiWS {key}={metadata.get(key)!r}, expected {value!r}")
        elif metadata.get("requires_joint_limits"):
            raise ValueError("Use the matching rollout_e031.sh or rollout_e032.sh for this PiWS server.")
        sources = {target: source for source, target in self.config.camera_name_map.items()}
        if (
            not isinstance(cameras, (list, tuple))
            or not cameras
            or len(set(cameras)) != len(cameras)
            or set(cameras) - sources.keys()
            or tuple(metadata.get("camera_names", cameras)) != tuple(cameras)
        ):
            raise ValueError(f"Invalid D4RT camera metadata: {cameras!r}.")
        return {sources[camera]: camera for camera in cameras}

    def connect(self) -> None:
        if self._connection is not None:
            return
        if not (_openpi_client_available and _websockets_available):
            raise ImportError(
                "Install OpenPI Client and websockets using the Split-ALOHA setup in README.md."
            )
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        timeout = self.config.request_timeout_s
        connection = connect(self.config.endpoint, open_timeout=timeout, close_timeout=1, compression=None)
        try:
            self._camera_map = self._validate_metadata(msgpack_numpy.unpackb(connection.recv(timeout)))
        except BaseException:
            connection.close()
            raise
        self._connection = connection

    def close(self) -> None:
        if self._paired is not None:
            self._paired.solver.close()
            self._paired = None
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def supports_rtc(self) -> bool:
        return self.config.rtc_training_max_delay > 0

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        spec = super().chunk_inference_spec()
        return replace(spec, modes=tuple(mode for mode in spec.modes if mode is not ExecutionMode.RTC_GUIDED))

    def reset(self) -> None:
        self._action_queue.clear()
        self._held = False
        if self._paired is not None:
            self._paired.reset()

    def get_optim_params(self) -> OptimizerParams:
        raise NotImplementedError("PiWS is an inference client.")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("PiWS is an inference client.")

    @staticmethod
    def _encode_image(value: Tensor, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        rgb = value.detach().cpu().numpy()
        if rgb.ndim != 4 or rgb.shape[:2] != (1, 3) or not np.isfinite(rgb).all():
            raise ValueError("D4RT images must be finite single-batch RGB tensors in BCHW order.")
        rgb = rgb[0].transpose(1, 2, 0)
        if rgb.dtype != np.uint8:
            rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        height, width = rgb.shape[:2]
        scale = 224 / max(height, width)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        padded = np.zeros((224, 224, 3), dtype=np.uint8)
        top, left = (224 - h) // 2, (224 - w) // 2
        padded[top : top + h, left : left + w] = cv2.resize(rgb, (w, h), interpolation=interpolation)
        return np.ascontiguousarray(padded.transpose(2, 0, 1))

    def predict_action_chunk(
        self, batch: dict[str, Any], *, inference_delay: int = 0, prev_chunk_left_over: Tensor | None = None,
    ) -> Tensor:
        if self.config.yawgain_variant:
            raise RuntimeError("E031/E032 require sync select_action for per-frame cuRobo IK")
        return self._request_chunk(batch, inference_delay=inference_delay, prev_chunk_left_over=prev_chunk_left_over)

    def _request_chunk(
        self,
        batch: dict[str, Any],
        *,
        inference_delay: int = 0,
        prev_chunk_left_over: Tensor | None = None,
    ) -> Tensor:
        self.connect()
        from openpi_client import msgpack_numpy

        started = time.perf_counter()
        state = batch[OBS_STATE].detach().cpu().numpy().astype(np.float32)
        if state.shape != (1, 14) or not np.isfinite(state).all():
            raise ValueError("D4RT state must contain one finite joint14 observation.")
        prompt = batch.get("task")
        if isinstance(prompt, (list, tuple)) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("D4RT requires a task prompt.")
        payload = {
            "state": state[0],
            "prompt": prompt,
            "images": {
                target: self._encode_image(
                    batch[f"observation.images.{source}"], cv2.INTER_AREA if self.config.yawgain_variant else cv2.INTER_LINEAR
                )
                for source, target in self._camera_map.items()
            },
        }
        if self.config.yawgain_variant and self.replay:
            payload["replay"] = True
        if not 0 <= inference_delay <= self.config.rtc_training_max_delay:
            raise ValueError("D4RT RTC delay exceeds the configured training limit.")
        if inference_delay:
            if prev_chunk_left_over is None or len(prev_chunk_left_over) < inference_delay:
                raise ValueError("D4RT RTC requires a committed joint14 prefix.")
            prefix = prev_chunk_left_over[:inference_delay].detach().cpu().numpy().astype(np.float32)
            if prefix.shape != (inference_delay, 14) or not np.isfinite(prefix).all():
                raise ValueError("D4RT RTC prefix must contain finite absolute joint14 actions.")
            payload.update(action_prefix=prefix, rtc_delay=inference_delay)

        assert self._connection is not None
        try:
            processed = time.perf_counter()
            request = msgpack_numpy.packb(payload)
            sent = time.perf_counter()
            self._connection.send(request)
            response = self._connection.recv(self.config.request_timeout_s)
            received = time.perf_counter()
            if isinstance(response, str):
                raise RuntimeError(f"D4RT inference failed: {response}")
            decoded = msgpack_numpy.unpackb(response)
            actions = np.asarray(decoded["actions"], dtype=np.float32)
            dim = 16 if self.config.yawgain_variant else 14
            if actions.shape != (self.config.chunk_size, dim) or not np.isfinite(actions).all():
                raise ValueError(f"Expected a finite PiWS action chunk of width {dim}")
        except Exception:
            self.close()
            raise
        result = torch.from_numpy(actions.copy()).unsqueeze(0).to(batch[OBS_STATE].device)
        if self.config.yawgain_variant:
            finished = time.perf_counter()
            server_ms = decoded.get("server_timing", {}).get("infer_ms")
            rtt = (received - sent) * 1000
            self._log_query({
                "variant": self.config.yawgain_variant,
                "query": self._trace_step // self.config.n_action_steps,
                "step": self._trace_step, "query_id": decoded.get("query_id"),
                "time_unix": time.time(), "replay": self.replay,
                "subtask": decoded.get("subtask"), "invalid_steps": decoded.get("invalid_steps", []),
                "ik_backend": "client_curobo", "server_ms": server_ms,
                "request_bytes": len(request), "response_bytes": len(response),
                "prepare_ms": (processed - started) * 1000, "pack_ms": (sent - processed) * 1000,
                "rtt_ms": rtt, "transport_ms": rtt - server_ms if server_ms is not None else None,
                "unpack_ms": (finished - received) * 1000, "total_ms": (finished - started) * 1000,
                **decoded.get("policy_timing", {}),
            })
        return result

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        if not self.config.yawgain_variant:
            if not self._action_queue:
                chunk = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
                self._action_queue.extend(chunk.unbind(dim=1))
            return self._action_queue.popleft()

        if self._paired is None or self._paired.bounds is None:
            raise RuntimeError("E031/E032 require local cuRobo and calibrated follower limits")
        if not self._action_queue:
            self._action_queue.extend(self._request_chunk(batch).unbind(dim=1))
        tcp = self._action_queue.popleft().detach().cpu().numpy()
        state = batch[OBS_STATE]
        command, info = self._paired.step(tcp, state.detach().cpu().numpy())
        info.update(step=self._trace_step, time_unix=time.time(), query_id=(self.last_trace or {}).get("query_id"))
        if info["hold"] and not self._held:
            logging.getLogger(__name__).warning("Paired hold at step %d: %s", self._trace_step, info["hold"])
        self._held = bool(info["hold"])
        if self._ik_path is not None:
            try:
                with self._ik_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(info, allow_nan=False) + "\n")
            except (OSError, ValueError):
                self._ik_path = None
                logging.getLogger(__name__).exception("Cannot write IK trace")
        self._trace_step += 1
        return torch.from_numpy(command).unsqueeze(0).to(state.device)
