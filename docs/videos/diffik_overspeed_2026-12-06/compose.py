#!/usr/bin/env python3
"""Compose synchronized DiffIK free/contact measurements without Isaac Sim.

Usage (the Isaac Lab Python environment contains the optional dependencies)::

  python compose.py --record RECORD_DIR --output comparison.mp4 --fps 25 --slow-motion 2

RECORD_DIR/measurements.json::

  {"physics_dt": 0.01, "velocity_limit_rad_s": 1.0,
   "joint_names": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
   "env_labels": ["Free motion", "Object contact"], "command_frame": "F/T sensor",
   "samples": [{"physics_sample_index": 0, "time_s": 0.0,
                "command": [0, 0, 0, 0, 0, 0], "policy_update": true,
                "envs": [{"qdot": [0, 0, 0, 0, 0, 0],
                          "contact_force_n": 0.0, "ik_delta_rad": [0,0,0,0,0,0]},
                         {"qdot": [0, 0, 0, 0, 0, 0], "contact_force_n": 0.0}]}]}

Images may be matching free/frame_0000.png and contact/frame_0000.png, or
one side-by-side captures/frame_0000.png (also directly under RECORD_DIR).
An image's integer index must have an exact measurement: never silently use
another sample. Per-environment command overrides the top-level command.
Optional environment values: ik_delta_rad (6-vector, scalar, or norm/max dict),
object_force_n, shelf_force_n, phase, policy_sample, policy_update/is_policy_step. Force vectors
are displayed by their Euclidean norm. Missing values are displayed as missing.
Commands are relative pose increments in m/rad, rendered as mm/mrad.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


BG = (13, 19, 29)
PANEL = (22, 31, 45)
TEXT = (234, 240, 248)
MUTED = (151, 168, 188)
GRID = (49, 63, 81)
COLORS = ((77, 190, 248), (255, 192, 92))
RED = (255, 100, 107)
GREEN = (118, 217, 166)
INDEX = re.compile(r"frame_(\d+)\.png$")
DEFAULT_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


@dataclass
class Captured:
    index: int
    time: float
    sample: dict
    images: tuple[Path, ...]


def numeric(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def vector(value, size=None):
    if not isinstance(value, (tuple, list)) or (size is not None and len(value) != size):
        return None
    vals = [numeric(item) for item in value]
    return None if any(item is None for item in vals) else np.asarray(vals, dtype=float)


def force(value):
    vals = vector(value)
    return float(np.linalg.norm(vals)) if vals is not None else numeric(value)


def fmt(value, digits=2):
    number = numeric(value)
    return "--" if number is None else f"{number:.{digits}f}"


def font(size, *, mono=False, bold=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    if bold:
        name += "-Bold"
    for path in (Path("/usr/share/fonts/truetype/dejavu") / f"{name}.ttf", Path(f"{name}.ttf")):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def indexed_images(directory):
    result = {}
    for path in directory.glob("frame_*.png"):
        match = INDEX.fullmatch(path.name)
        if match:
            result[int(match.group(1))] = path
    return result


def load_record(record):
    metadata = json.loads((record / "measurements.json").read_text())
    samples = metadata["samples"]
    if isinstance(samples, dict):
        samples = [dict(value, physics_sample_index=int(key)) for key, value in samples.items()]
    by_index = {}
    for sample in samples:
        idx = int(sample["physics_sample_index"])
        if idx in by_index:
            raise ValueError(f"Duplicate measurement index {idx}.")
        if "time_s" not in sample:
            sample["time_s"] = idx * float(metadata["physics_dt"])
        if numeric(sample["time_s"]) is None:
            raise ValueError(f"Nonfinite measurement time at index {idx}.")
        if not isinstance(sample.get("envs"), list) or len(sample["envs"]) != 2:
            raise ValueError(f"Measurement {idx} must contain exactly two envs.")
        by_index[idx] = sample
    if not by_index:
        raise ValueError("No measurements found.")
    free, contact = indexed_images(record / "free"), indexed_images(record / "contact")
    if free or contact:
        if not free or free.keys() != contact.keys():
            raise ValueError("free/ and contact/ must contain matching frame indices.")
        paths = {idx: (free[idx], contact[idx]) for idx in free}
    else:
        joint = indexed_images(record / "captures") or indexed_images(record)
        paths = {idx: (path,) for idx, path in joint.items()}
    if not paths:
        raise ValueError("No frame_*.png captures found.")
    missing = sorted(paths.keys() - by_index.keys())
    if missing:
        raise ValueError(f"Captures without exact measurements: {missing[:10]}")
    captures = [Captured(idx, float(by_index[idx]["time_s"]), by_index[idx], images)
                for idx, images in paths.items()]
    captures.sort(key=lambda item: item.time)
    if any(right.time <= left.time for left, right in zip(captures, captures[1:])):
        raise ValueError("Capture timestamps must be strictly increasing.")
    samples = sorted(by_index.values(), key=lambda item: item["time_s"])
    return metadata, samples, captures


def qdot(env):
    return vector(env.get("qdot", env.get("joint_velocities_rad_s")), 6)


def command(metadata, sample, env):
    value = env.get("command", sample.get("command", metadata.get("command")))
    if isinstance(value, dict):
        if "position_m" in value and "rotation_rad" in value:
            value = list(value["position_m"]) + list(value["rotation_rad"])
        else:
            value = [value.get(key) for key in ("dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad", "rz_rad")]
    return vector(value, 6)


def policy_flag(metadata, sample, env):
    for obj in (env, sample):
        if "policy_sample" in obj:
            return "policy-step end / termination check" if bool(obj["policy_sample"]) else "physics substep"
        for key in ("policy_update", "is_policy_step"):
            if key in obj:
                return "policy update" if bool(obj[key]) else "physics substep"
    if metadata.get("policy_decimation"):
        return ("policy update" if int(sample["physics_sample_index"]) % int(metadata["policy_decimation"]) == 0
                else "physics substep")
    return "physics sample"


def ik_text(value):
    vals = vector(value, 6)
    if vals is not None:
        return f"IK target delta: max {np.abs(vals).max():.4f} | norm {np.linalg.norm(vals):.4f} rad"
    if isinstance(value, dict):
        maximum = value.get("max", value.get("max_abs", value.get("max_rad")))
        norm = value.get("norm", value.get("norm_rad"))
        return f"IK target delta: max {fmt(maximum, 4)} | norm {fmt(norm, 4)} rad"
    return "IK target delta: --" if numeric(value) is None else f"IK target delta: {float(value):.4f} rad"


class Composer:
    def __init__(self, metadata, samples, width, view_height, slow_motion):
        self.metadata, self.samples = metadata, samples
        self.width, self.half = width, width // 2
        self.top, self.label_h, self.view_h, self.stats_h, self.chart_h, self.foot_h = 80, 34, view_height, 278, 132, 32
        self.image_y = self.top + self.label_h
        self.stats_y = self.image_y + view_height
        self.chart_y = self.stats_y + self.stats_h
        self.height = self.chart_y + self.chart_h + self.foot_h
        self.height += self.height % 2
        self.limit = float(metadata.get("velocity_limit_rad_s", 1.0))
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError("Velocity limit must be finite and positive.")
        self.labels = metadata.get("env_labels", ["Free motion", "Object contact"])
        if len(self.labels) != 2:
            raise ValueError("env_labels must contain two labels.")
        self.joint_names = metadata.get("joint_names", DEFAULT_JOINTS)
        if len(self.joint_names) != 6:
            raise ValueError("joint_names must contain six arm joints.")
        self.slow_motion = slow_motion
        self.font_title, self.font_heading = font(25, bold=True), font(20, bold=True)
        self.font_text, self.font_small, self.font_mono = font(17), font(15), font(17, mono=True)
        self.times = np.asarray([item["time_s"] for item in samples], dtype=float)
        self.maximum = []
        for env_idx in range(2):
            series = []
            for item in samples:
                vals = qdot(item["envs"][env_idx])
                series.append(float(np.abs(vals).max()) if vals is not None else math.nan)
            self.maximum.append(np.asarray(series))
        finite = np.concatenate(self.maximum)
        finite = finite[np.isfinite(finite)]
        self.bar_scale = max(2 * self.limit, float(np.quantile(finite, .98)) if finite.size else 0.)
        self.chart_scale = max(1.25 * self.limit, float(finite.max()) if finite.size else 0.) * 1.05
        self.timeline = self.make_timeline()

    def make_timeline(self):
        image = Image.new("RGB", (self.width, self.chart_h), PANEL)
        draw = ImageDraw.Draw(image)
        self.plot = (65, 34, self.width - 28, self.chart_h - 26)
        x0, y0, x1, y1 = self.plot
        lo, hi = float(self.times[0]), float(self.times[-1])
        self.time_lo, self.time_hi = lo, max(hi, lo + float(self.metadata.get("physics_dt", .01)))
        draw.text((22, 7), "Measured max |joint velocity| over time", font=self.font_small, fill=TEXT)
        for step in range(5):
            x = x0 + step * (x1 - x0) / 4
            draw.line((x, y0, x, y1), fill=GRID)
            t = self.time_lo + step * (self.time_hi - self.time_lo) / 4
            draw.text((x - 15, y1 + 5), f"{t:.1f}s", font=self.font_small, fill=MUTED)
        y_limit = y1 - self.limit / self.chart_scale * (y1 - y0)
        for x in range(x0, x1, 12):
            draw.line((x, y_limit, min(x + 7, x1), y_limit), fill=RED, width=1)
        draw.text((6, y_limit - 9), f"{self.limit:g}", font=self.font_small, fill=RED)
        draw.text((8, y0 - 1), f"{self.chart_scale:.1f}", font=self.font_small, fill=MUTED)
        for env_idx, series in enumerate(self.maximum):
            points = []
            for t, val in zip(self.times, series):
                if not math.isfinite(val):
                    if len(points) > 1:
                        draw.line(points, fill=COLORS[env_idx], width=2)
                    points = []
                    continue
                points.append((x0 + (t - self.time_lo) / (self.time_hi - self.time_lo) * (x1 - x0),
                               y1 - val / self.chart_scale * (y1 - y0)))
            if len(points) > 1:
                draw.line(points, fill=COLORS[env_idx], width=2)
        return image

    def scene_image(self, capture):
        image = Image.new("RGB", (self.width, self.view_h), (4, 7, 12))
        if len(capture.images) == 1:
            with Image.open(capture.images[0]) as source:
                source = ImageOps.contain(source.convert("RGB"), (self.width, self.view_h), Image.Resampling.LANCZOS)
                image.paste(source, ((self.width - source.width) // 2, (self.view_h - source.height) // 2))
        else:
            for case, path in enumerate(capture.images):
                with Image.open(path) as source:
                    source = ImageOps.contain(source.convert("RGB"), (self.half, self.view_h), Image.Resampling.LANCZOS)
                    image.paste(source, (case * self.half + (self.half - source.width) // 2,
                                         (self.view_h - source.height) // 2))
        return image

    def compose(self, capture):
        image = Image.new("RGB", (self.width, self.height), BG)
        draw = ImageDraw.Draw(image)
        title = str(self.metadata.get("title", "DiffIK | free motion and object contact"))
        draw.text((22, 10), title, font=self.font_title, fill=TEXT)
        frame = self.metadata.get("command_frame", "F/T sensor")
        draw.text((22, 45), f"Relative commands in {frame} frame  |  measured arm joint velocity  |  limit {self.limit:g} rad/s",
                  font=self.font_text, fill=MUTED)
        stamp = f"t = {capture.time:.3f} s   physics sample {capture.index}"
        draw.text((self.width - draw.textlength(stamp, font=self.font_mono) - 24, 14), stamp,
                  font=self.font_mono, fill=TEXT)
        image.paste(self.scene_image(capture), (0, self.image_y))
        for case in range(2):
            x = case * self.half
            env = capture.sample["envs"][case]
            color = COLORS[case]
            draw.rectangle((x, self.top, x + self.half - 1, self.top + self.label_h), fill=PANEL)
            draw.rectangle((x, self.top, x + 5, self.chart_y), fill=color)
            draw.text((x + 22, self.top + 4), str(self.labels[case]), font=self.font_heading, fill=color)
            flag = policy_flag(self.metadata, capture.sample, env)
            phase = env.get("phase", capture.sample.get("phase"))
            if phase:
                flag = f"{phase} | {flag}"
            draw.text((x + self.half - draw.textlength(flag, font=self.font_small) - 18, self.top + 8), flag,
                      font=self.font_small, fill=MUTED)
            self.draw_stats(draw, capture, env, case)
        draw.line((self.half, self.top, self.half, self.chart_y), fill=GRID, width=2)
        image.paste(self.timeline, (0, self.chart_y))
        x0, y0, x1, y1 = self.plot
        cursor_x = x0 + (capture.time - self.time_lo) / (self.time_hi - self.time_lo) * (x1 - x0)
        draw.line((cursor_x, self.chart_y + y0 - 4, cursor_x, self.chart_y + y1 + 1), fill=TEXT, width=2)
        note = self.metadata.get("footer", "Same physics-sample index in both views; no policy episode reset during the probe.")
        if not self.metadata.get("no_episode_reset", False):
            note = self.metadata.get("footer", "Both views and measurements use the same physics-sample index.")
        playback = f"Playback {1 / self.slow_motion:g}x"
        draw.text((22, self.height - 25), str(note), font=self.font_small, fill=MUTED)
        draw.text((self.width - draw.textlength(playback, font=self.font_small) - 20, self.height - 25), playback,
                  font=self.font_small, fill=TEXT)
        return image

    def draw_stats(self, draw, capture, env, case):
        x, y = case * self.half + 22, self.stats_y + 12
        cmd = command(self.metadata, capture.sample, env)
        if cmd is None:
            line, rotation = "command xyz: -- mm", "command rot: -- mrad"
        else:
            line = "command xyz [mm]:   " + "  ".join(f"{v:+7.2f}" for v in cmd[:3] * 1000)
            rotation = "command rot [mrad]: " + "  ".join(f"{v:+7.2f}" for v in cmd[3:] * 1000)
        draw.text((x, y), line, font=self.font_mono, fill=TEXT)
        draw.text((x, y + 23), rotation, font=self.font_mono, fill=TEXT)
        vals = qdot(env)
        maximum = float(np.abs(vals).max()) if vals is not None else None
        over = maximum is not None and maximum > self.limit
        draw.text((x, y + 52), f"max |qdot| {fmt(maximum, 3)} rad/s", font=self.font_heading, fill=RED if over else GREEN)
        draw.text((x + 338, y + 54), "OVER LIMIT" if over else ("within limit" if maximum is not None else "missing measurement"),
                  font=self.font_small, fill=RED if over else MUTED)
        table_y = y + 88
        for joint_idx, name in enumerate(self.joint_names):
            row = table_y + joint_idx * 20
            name = str(name).removesuffix("_joint")
            value = float(vals[joint_idx]) if vals is not None else None
            draw.text((x, row), name, font=self.font_small, fill=MUTED)
            draw.text((x + 190, row), f"{value:+7.3f}" if value is not None else "     --", font=self.font_mono,
                      fill=RED if value is not None and abs(value) > self.limit else TEXT)
            bx, by, bw = x + 292, row + 5, self.half - 340
            draw.rectangle((bx, by, bx + bw, by + 8), fill=GRID)
            if value is not None:
                end = bx + min(abs(value) / self.bar_scale, 1.) * bw
                draw.rectangle((bx, by, end, by + 8), fill=RED if abs(value) > self.limit else COLORS[case])
            tick = bx + self.limit / self.bar_scale * bw
            draw.line((tick, by - 2, tick, by + 10), fill=TEXT)
        draw.text((x, y + 214), ik_text(env.get("ik_delta_rad")), font=self.font_small, fill=MUTED)
        if "object_force_n" in env or "shelf_force_n" in env:
            forces = f"Contact [N]: object {fmt(force(env.get('object_force_n')))}  |  shelf {fmt(force(env.get('shelf_force_n')))}"
        else:
            forces = f"{self.metadata.get('contact_force_label', 'Contact force norm')} [N]: {fmt(force(env.get('contact_force_n')))}"
        draw.text((x, y + 239), forces, font=self.font_small, fill=TEXT)


def ffmpeg_binary(explicit):
    if explicit:
        return explicit
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as error:
        raise RuntimeError("ffmpeg not found; install imageio-ffmpeg or supply --ffmpeg.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.)
    parser.add_argument("--slow-motion", type=float, default=1., help="2 creates half-speed playback.")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--view-height", type=int, default=450)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--preview", type=Path, help="Save the frame with greatest measured max joint speed.")
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0 or not math.isfinite(args.slow_motion) or args.slow_motion <= 0:
        parser.error("fps and slow-motion must be finite and positive.")
    if args.width < 1280 or args.width % 2 or args.view_height < 150:
        parser.error("width must be even and >=1280; view-height must be >=150.")
    metadata, samples, captures = load_record(args.record)
    composer = Composer(metadata, samples, args.width, args.view_height, args.slow_motion)
    times = [capture.time for capture in captures]
    frame_dt = float(np.median(np.diff(times))) if len(times) > 1 else float(metadata.get("physics_dt", .01))
    duration = times[-1] - times[0] + frame_dt
    frames = max(1, math.ceil(duration * args.slow_motion * args.fps))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command_line = [ffmpeg_binary(args.ffmpeg), "-y", "-hide_banner", "-loglevel", "warning",
                    "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{composer.width}x{composer.height}", "-r", str(args.fps), "-i", "-", "-an",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(args.output)]
    process = subprocess.Popen(command_line, stdin=subprocess.PIPE)
    try:
        selected, rendered = None, None
        for frame_index in range(frames):
            t = times[0] + frame_index / (args.fps * args.slow_motion)
            current = max(0, min(bisect_right(times, t) - 1, len(captures) - 1))
            if current != selected:
                selected, rendered = current, composer.compose(captures[current]).tobytes()
            process.stdin.write(rendered)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the video.")
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    if args.preview:
        def peak(capture):
            vals = [qdot(env) for env in capture.sample["envs"]]
            return max((float(np.abs(v).max()) for v in vals if v is not None), default=0.)
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        composer.compose(max(captures, key=peak)).save(args.preview)
    print(json.dumps({"output": str(args.output), "captures": len(captures), "encoded_frames": frames,
                      "fps": args.fps, "playback_speed": 1 / args.slow_motion,
                      "duration_s": frames / args.fps, "size": [composer.width, composer.height]}, indent=2))


if __name__ == "__main__":
    main()
