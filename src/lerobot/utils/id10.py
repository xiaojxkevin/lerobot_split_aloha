"""Frozen Near15 layouts for paired E031/E032 hardware evaluation."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
from PIL import Image, ImageDraw

from lerobot.utils.rerun_visualization import init_rerun, log_rerun_data

LOG = logging.getLogger(__name__)
IDS = (0, 2, 3, 4, 5, 7, 11, 12, 16, 19)


def load_cases(folder: Path) -> tuple[dict, list[Image.Image]]:
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = manifest["cases"]
    if [row["index"] for row in rows] != list(IDS) or len({r["sha256"] for r in rows}) != len(IDS):
        raise ValueError("Unexpected or duplicate ID10 cases")
    refs = []
    for number, row in enumerate(rows):
        path = folder / f"id{number}.png"
        if row["episode"] != number or row["group"] != "id" or row["seed"] != 930520000 + row["index"]:
            raise ValueError(f"Unexpected case metadata in {path}")
        if path.name != row["file"] or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Invalid reference {path}")
        with Image.open(path) as image:
            if image.size != (640, 480):
                raise ValueError(f"Expected 640x480 for {path}")
            refs.append(image.convert("RGB"))
    return manifest, refs


class IDLayouts:
    """Only read the live head buffer. Leave the arm watchdog and homing on the main thread."""

    def __init__(self, folder: Path, root: Path, variant: str, count: int):
        manifest, self.refs = load_cases(folder)
        self.start_id = int(os.getenv("ID10_START_ID", "0"))
        if variant not in ("e031", "e032") or not 0 <= self.start_id < len(IDS) or count != len(IDS) - self.start_id:
            raise ValueError("ID10 requires E031 or E032 and all layouts from the selected ID through id9")
        # Dataset episodes restart at zero in a fresh run. Keep the original layout and SIM IDs.
        manifest["start_id"] = self.start_id
        manifest["cases"] = [
            dict(case, layout_id=case["episode"], episode=episode)
            for episode, case in enumerate(manifest["cases"][self.start_id :])
        ]
        self.variant = variant
        self.output = Path(root) / "layouts"
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "manifest.json").write_text(json.dumps(dict(manifest, variant=variant), indent=2))
        self.ready = Event()
        self.stop = Event()
        self.error = None
        self.last = 0.0
        self.alpha = 0.5
        self.worker = None
        self.initialized = False

    def begin(self, camera, index: int) -> None:
        index += self.start_id
        self.ready.clear()
        self.stop.clear()
        self.error = None
        self.last = 0.0
        LOG.info("Adjust layout %d/10 | SIM ID %02d | Up/Down: opacity, n: start", index+1, IDS[index])
        self.worker = Thread(target=self._preview, args=(camera, index), daemon=True)
        self.worker.start()

    def _preview(self, camera, index: int) -> None:
        try:
            if not self.initialized:
                init_rerun("lerobot_rollout_layout", ip=os.environ["LAYOUT_DISPLAY_IP"],
                           port=int(os.environ["LAYOUT_DISPLAY_PORT"]))
                self.initialized = True
            while not self.stop.is_set():
                frame = Image.fromarray(camera.read_latest())
                mixed = Image.blend(frame, self.refs[index], self.alpha)
                draw = ImageDraw.Draw(mixed)
                draw.rectangle((0, 0, 245, 18), fill="black")
                draw.text((5, 1), f"{self.variant.upper()}   id{index}   SIM {IDS[index]:02d}   {self.alpha:.0%}", fill="white")
                log_rerun_data(observation={"initial_layout": np.asarray(mixed)}, compress_images=True)
                self.last = time.monotonic()
                self.ready.set()
                self.stop.wait(0.1)
        except Exception as exc:
            self.error = exc
            self.ready.clear()

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError("Layout overlay failed") from self.error

    def can_start(self) -> bool:
        return self.ready.is_set() and time.monotonic() - self.last < 1.0

    def end(self) -> None:
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=2)
            if self.worker.is_alive():
                raise RuntimeError("Cannot stop layout preview")
        self.ready.clear()
        self.check()

    def snapshot(self, camera, index: int) -> None:
        # A retry reuses the same dataset slot and replaces its discarded alignment.
        live = Image.fromarray(camera.read_latest())
        pair = Image.new("RGB", (1280, 480))
        pair.paste(live, (0, 0))
        layout_id = self.start_id + index
        pair.paste(self.refs[layout_id], (640, 0))
        pair.save(self.output / f"episode_{index:06d}_id_{IDS[layout_id]:02d}.png")
        LOG.info("%s | episode %d | id%d | SIM ID %02d", self.variant.upper(), index, layout_id, IDS[layout_id])
