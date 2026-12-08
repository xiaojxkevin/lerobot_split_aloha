"""Rerun preview for aligning a live camera to reference images."""

import logging
from contextlib import ExitStack
from threading import Event

import numpy as np
from PIL import Image

from lerobot.cameras import CameraConfig, ColorMode, make_cameras_from_configs

from .keyboard_input import create_key_listener
from .rerun_visualization import init_rerun, log_rerun_data, shutdown_rerun


def preview_layout(
    camera_config: CameraConfig,
    references: list[tuple[str, Image.Image]],
    *,
    alpha: float = 0.5,
    display_ip: str | None = None,
    display_port: int | None = None,
    confirm_replay: bool = False,
    confirmation_action: str | None = None,
) -> bool:
    """Show a live overlay and return whether the operator confirmed the requested action."""
    if not 0 <= alpha <= 1:
        raise ValueError("Layout alpha must be in [0, 1].")
    if not references:
        raise ValueError("At least one layout reference is required.")

    index = 0
    displayed = Event()
    confirmed = Event()
    cancelled = Event()
    action = confirmation_action or ("replay" if confirm_replay else None)
    confirm_keys = ("right", "n") if confirm_replay else ("n",)
    confirm_hint = "Right/n" if confirm_replay else "n"
    controls = (
        f"{confirm_hint} to start {action}, Esc/q to cancel"
        if action
        else "Left/Right to select reference, Up/Down to adjust opacity, Esc/q to quit"
    )

    def on_key(key: str) -> None:
        nonlocal alpha, index
        key = key.lower()
        if key in ("esc", "q"):
            cancelled.set()
        elif action:
            if key in confirm_keys and displayed.is_set():
                confirmed.set()
        elif key in ("left", "right"):
            index = (index + (1 if key == "right" else -1)) % len(references)
        elif key in ("up", "down"):
            alpha = min(1.0, max(0.0, alpha + (0.05 if key == "up" else -0.05)))

    camera = make_cameras_from_configs({"layout": camera_config})["layout"]
    with ExitStack() as resources:
        listener = create_key_listener(on_key, controls_help=controls)
        if listener is None:
            raise RuntimeError("Initial layout requires a keyboard listener or an interactive terminal.")
        resources.callback(listener.stop)
        resources.enter_context(camera)
        session = f"lerobot_{action}_layout" if action else "lerobot_head_camera_calibration"
        init_rerun(session, ip=display_ip, port=display_port)
        resources.callback(shutdown_rerun)
        logging.info("%s.", controls)
        previous_index = None
        while not (confirmed.is_set() or cancelled.is_set()):
            frame = camera.async_read()
            if getattr(camera_config, "color_mode", ColorMode.RGB) == ColorMode.BGR:
                frame = frame[..., ::-1]
            live = Image.fromarray(frame).convert("RGB")
            current_index = index
            name, reference = references[current_index]
            if current_index != previous_index:
                logging.info("Layout reference: %s", name)
                previous_index = current_index
            if reference.size != live.size:
                reference = reference.resize(live.size, Image.Resampling.BILINEAR)
            overlay = Image.blend(live, reference, alpha)
            log_rerun_data(observation={"initial_layout": np.asarray(overlay)}, compress_images=True)
            displayed.set()
            cancelled.wait(0.1)
    return confirmed.is_set() and not cancelled.is_set()
