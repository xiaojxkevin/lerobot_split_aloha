"""Render a saved E031 or E032 query trace against the camera streams in a LeRobot v3 episode."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq

CAMERAS = ("fixed_front", "left_arm", "right_arm")
STAGES = (
    ("transport_ms", "Transport*", "#59c4de"),
    ("prefill_ms", "Vision + prompt", "#94a9ee"),
    ("subtask_ms", "Subtask", "#ffb45f"),
    ("flow_ms", "Flow matching", "#61d6ac"),
    ("ik_ms", "IK", "#cb9bea"),
    ("other_ms", "Other", "#8493a8"),
)
WIDTH, HEIGHT = 1440, 720
INK, MUTED, BACK = "#f4f7fc", "#b2c2d8", "#101929"


def episode_info(root, index):
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for item in pq.read_table(path).to_pylist():
            if item["episode_index"] == index:
                return item
    raise ValueError(f"Episode {index} is missing from {root}")


def read_rows(path, count):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["step"] < count]
    if [r["step"] for r in rows] != list(range(0, count, 25)):
        raise ValueError("Expected one query per 25 recorded steps, starting at zero")
    if len({r["replay"] for r in rows}) != 1:
        raise ValueError("Cannot mix live and replay queries")
    local_ik = path.with_suffix(".ik.jsonl")
    ticks = {}
    if local_ik.exists() and rows and rows[0].get("ik_backend") == "client_curobo":
        ticks = {t["step"]: t for t in map(json.loads, local_ik.read_text().splitlines())}
    for row in rows:
        for key, _, _ in STAGES[:-1]:
            row.setdefault(key, None)
        if row.get("ik_backend") == "client_curobo":
            # Per-tick IK runs after the network request and is excluded from its latency.
            start = row["step"]
            frames = [ticks[k] for k in range(start, min(start + 25, count))
                      if k in ticks and ticks[k].get("query_id") == row.get("query_id")]
            row["holds"] = {t["step"]: t["hold"] for t in frames if t["hold"]}
            row["ik_frame_ms"] = float(np.mean([t["ik_ms"] for t in frames])) if frames else None
            row["rate_limited_frames"] = sum(t.get("scale", 1) < 1 for t in frames)
        row["other_ms"] = row["total_ms"] - sum(row[key] or 0 for key, _, _ in STAGES[:-1])
        row["subtask"] = row["subtask"] or {"text": "No decoded subtask", "tokens": 0, "eos": False}
    return rows


def export_table(rows, path):
    flat = [{**{k: v for k, v in row.items() if k != "subtask"}, **row["subtask"]} for row in rows]
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    for key in [*(s[0] for s in STAGES), "total_ms"]:
        values = np.array([r[key] for r in rows if r[key] is not None])
        if len(values):
            print(f"{key:16s} mean {values.mean():6.1f}  p50 {np.median(values):6.1f}  p95 {np.percentile(values,95):6.1f}")


def parts(row):
    text = row["subtask"]["text"]
    now, _, following = text.removeprefix("Current subtask: ").partition(". Following subtasks in this chunk: ")
    return now, following or "—"


def phase(row):
    current, _ = parts(row)
    colors = {"pick": "#53c5ea", "place": "#66d6a8", "return": "#cab3f6"}
    return colors.get(current.partition(" ")[0], "#e7a755")


def panel(rows, i, count):
    row = rows[i]
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BACK)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=20, color=INK, bold=False, width=1420):
        while True:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
            if draw.textlength(text, font=font) <= width or size <= 12:
                break
            size -= 1
        draw.text((x, y), text, font=font, fill=color, anchor="lm")

    label(24, 28, row.get("variant", "e031").upper(), 26, bold=True)
    label(118, 28, "OFFLINE REPLAY" if row["replay"] else "RECORDED SUBTASK", 19, "#ffb45f", True)
    label(506, 28, f"Query {i + 1:02d} / {len(rows)}     ·     Frames {row['step']}–{min(count, row['step'] + 25) - 1}", 19)
    label(1130, 28, f"{row['subtask']['tokens']} tokens     /     {row['total_ms']:.0f} ms", 23, bold=True)
    for j, name in enumerate(("FRONT", "LEFT WRIST", "RIGHT WRIST")):
        label(j * 480 + 24, 438, name, 16, MUTED, True)
    for j, q in enumerate(rows):
        start = 24 + round(1392 * q["step"] / count)
        end = 24 + round(1392 * min(count, q["step"] + 25) / count)
        draw.rectangle((start, 461, end - 2, 475), fill=phase(q))
    now, following = parts(row)
    label(24, 511, "CURRENT", 18, phase(row), True)
    label(172, 511, now, 29, bold=True, width=1238)
    label(24, 551, "NEXT", 18, MUTED, True)
    label(172, 551, following, 22, width=1238)
    x = 24
    for key, _, color in STAGES:
        end = x + 1392 * max(row[key] or 0, 0) / row["total_ms"]
        if end > x:
            draw.rectangle((round(x), 583, round(end), 595), fill=color)
        x = end
    for j, (key, title, color) in enumerate(STAGES):
        x = 24 + j * 232
        if key == "ik_ms" and "ik_frame_ms" in row:
            key, title = "ik_frame_ms", "IK / frame"
        label(x, 622, title, 18, color, True)
        label(x, 655, "—" if row[key] is None else f"{row[key]:.1f} ms", 24, bold=True)
    label(24, 696, "* WebSocket round trip less server inference. Timeline follows recorded frames at dataset FPS.", 16, MUTED)
    return np.array(canvas)


def render(root, episode, trace, output):
    info = json.loads((root / "meta/info.json").read_text())
    meta = episode_info(root, episode)
    fps, count = int(info["fps"]), meta["length"]
    rows = read_rows(trace, count)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_table(rows, output)
    starts = [r["step"] for r in rows]
    with ExitStack() as stack:
        cameras = []
        for name in CAMERAS:
            key = f"observation.images.{name}"
            prefix = f"videos/{key}/"
            path = info["video_path"].format(video_key=key, chunk_index=meta[prefix + "chunk_index"],
                                             file_index=meta[prefix + "file_index"])
            video = stack.enter_context(av.open(str(root / path)))
            frames = video.decode(video=0)
            for _ in range(round(meta[prefix + "from_timestamp"] * fps)):
                next(frames)
            cameras.append(frames)
        writer = stack.enter_context(av.open(str(output), mode="w", options={"movflags": "+faststart"}))
        stream = writer.add_stream("libx264", rate=fps, options={"crf": "19", "preset": "veryfast"})
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.thread_count = 4
        previous = -1
        for step in range(count):
            i = bisect_right(starts, step) - 1
            if i != previous:
                base = panel(rows, i, count)
                previous = i
            frame = base.copy()
            for j, frames in enumerate(cameras):
                frame[56:416, j * 480 : (j + 1) * 480] = next(frames).reformat(480, 360, "rgb24").to_ndarray()
            x = 24 + round(1392 * step / count)
            frame[455:481, x - 2 : x + 2] = 255
            jump = rows[i].get("jump_hold_from")
            hold = jump if jump is not None else rows[i].get("ik_hold_from")
            reason = rows[i].get("holds", {}).get(step)
            if reason or (hold is not None and step - starts[i] >= hold):
                frame[418:424, :] = [246, 99, 86]
                badge = Image.new("RGB", (205, 32), "#982c23")
                ImageDraw.Draw(badge).text(
                    (10, 16), "JOINT JUMP HOLD" if jump is not None or reason == "jump" else "IK HOLD",
                    font=ImageFont.truetype("DejaVuSans-Bold.ttf", 18), fill="white", anchor="lm",
                )
                frame[66:98, 10:215] = np.asarray(badge)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variant", choices=("e031", "e032"), default="e031")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--trace", type=Path, help="Override the saved client JSONL for an offline replay.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all", action="store_true", help="Render all saved episodes with a matching live trace.")
    args = parser.parse_args()
    if args.all and (args.trace or args.output):
        parser.error("--all uses the dataset trace and output paths")
    indices = range(json.loads((args.root / "meta/info.json").read_text())["total_episodes"]) if args.all else [args.episode]
    for index in indices:
        stem = args.root / args.variant / f"episode_{index:06d}"
        trace = args.trace or stem.with_suffix(".jsonl")
        if args.all and not trace.is_file():
            continue
        output = args.output or stem.with_suffix(".mp4")
        render(args.root, index, trace, output)
        print(f"Saved {output}")
