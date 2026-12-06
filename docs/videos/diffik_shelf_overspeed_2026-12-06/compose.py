#!/usr/bin/env python3
"""Render paired DiffIK shelf-contact fixtures with distinct force channels.

Uses the previously validated composer, preserving exact image/measurement
synchronization and its --fps, --slow-motion, --preview, and layout options.
The input is RECORD/measurements.json plus captures/frame_INDEX.png (a paired
view) or matching free/ and contact/ image directories.

Each sample contains two env dictionaries. Force magnitudes in newtons:
    object_force_n        hand-to-object
    shelf_force_n         hand-to-shelf
    object_shelf_force_n  object-to-shelf

Vectors are shown as their norms. Missing channels stay '--', never zero.
Optional env fields: grip_valid (a probe-defined boolean check), phase, and
shelf_displacement_m (scalar or vector, displayed in millimeters).
The wrapper does not modify the input record. --title and --labels override
only the displayed metadata. It performs CPU image composition/encoding only.

Example:
  python compose_shelf.py --record CASE_DIR --output VIDEO.mp4 \
      --title 'DiffIK | object against shelf wall' \
      --labels 'Open support' 'Shelf wall' --slow-motion 2 --preview PEAK.png
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys


DEFAULT_BASE = Path(__file__).resolve().parent.parent / "diffik_overspeed_2026-12-06" / "compose.py"


def load_base(path):
    if not path.is_file():
        raise FileNotFoundError(f"Base composer is missing: {path}. Supply --base-compose PATH.")
    spec = importlib.util.spec_from_file_location("diffik_shelf_base_composer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load composer {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def install_shelf_composer(base, *, title=None, labels=None):
    original_loader = base.load_record
    original_composer = base.Composer

    def load_record(path):
        metadata, samples, captures = original_loader(path)
        metadata = dict(metadata)
        metadata["footer"] = "Velocity at the displayed sample. Forces show the peak in each 20 ms policy step."
        if title is not None:
            metadata["title"] = title
        else:
            metadata.setdefault("title", "DiffIK | free space and shelf contact")
        if labels is not None:
            metadata["env_labels"] = list(labels)
        return metadata, samples, captures

    class ShelfComposer(original_composer):
        def __init__(self, metadata, samples, width, view_height, slow_motion):
            super().__init__(metadata, samples, width, view_height, slow_motion)
            # The former one-line summary becomes three unambiguous channels.
            self.stats_h += 48
            self.chart_y += 48
            self.height += 48
            self.samples_by_index = {sample["physics_sample_index"]: sample for sample in samples}

        def make_timeline(self):
            timeline = super().make_timeline()
            draw = base.ImageDraw.Draw(timeline)
            markers = (
                ("first_object_shelf_s", "Can touches shelf", "#b982f6"),
                ("first_hand_shelf_s", "Hand touches shelf", "#f5ce74"),
            )
            contact = self.metadata["summary"]["shelf"]
            x0, y0, x1, y1 = self.plot
            label_x = 420
            for key, label, color in markers:
                contact_time = contact.get(key)
                if contact_time is None:
                    continue
                x = x0 + (contact_time - self.time_lo) / (self.time_hi - self.time_lo) * (x1 - x0)
                draw.line((x, y0, x, y1), fill=color, width=1)
                text = f"{label} {contact_time:.2f}s"
                draw.text((label_x, 7), text, font=self.font_small, fill=color)
                label_x += draw.textlength(text, font=self.font_small) + 26
            return timeline

        def draw_stats(self, draw, capture, env, case):
            super().draw_stats(draw, capture, env, case)
            x, y = case * self.half + 22, self.stats_y + 12
            # Erase only the old force summary, preserving commands, joint
            # values, IK target delta, and the case-color separator.
            draw.rectangle((x, y + 236, (case + 1) * self.half - 12, y + 305), fill=base.BG)
            channels = (
                ("Hand - object", "object_force_n"),
                ("Hand - shelf", "shelf_force_n"),
                ("Object - shelf", "object_shelf_force_n"),
            )
            for row, (label, key) in enumerate(channels):
                yy = y + 239 + 23 * row
                start = self.samples_by_index.get(capture.index - 1)
                values = [base.force(env.get(key))]
                if start is not None:
                    values.append(base.force(start["envs"][case].get(key)))
                value = max((force for force in values if force is not None), default=None)
                draw.text((x, yy), label, font=self.font_text, fill=base.MUTED)
                draw.text((x + 190, yy), f"{base.fmt(value, 3):>10} N", font=self.font_mono,
                          fill=base.TEXT if value is None or value == 0 else base.COLORS[case])
                if value is None:
                    draw.text((x + 342, yy), "not recorded", font=self.font_small, fill=base.MUTED)
            if env.get("grip_valid") is not None:
                valid = bool(env["grip_valid"])
                draw.text((x + 445, y + 239), f"Grip check: {'PASS' if valid else 'FAIL'}",
                          font=self.font_text, fill=base.GREEN if valid else base.RED)
            if "shelf_displacement_m" in env:
                displacement = base.force(env["shelf_displacement_m"])
                millimeters = None if displacement is None else displacement * 1000.
                draw.text((x + 445, y + 262), f"Shelf shift: {base.fmt(millimeters, 3)} mm",
                          font=self.font_text, fill=base.MUTED)

    base.load_record = load_record
    base.Composer = ShelfComposer
    return ShelfComposer


def main():
    # Leave the validated base CLI in charge of all encoding and timing flags.
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--base-compose", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--title")
    parser.add_argument("--labels", nargs=2, metavar=("REFERENCE", "COMPARISON"))
    args, remaining = parser.parse_known_args()
    base = load_base(args.base_compose)
    install_shelf_composer(base, title=args.title, labels=args.labels)
    if "--help" in remaining or "-h" in remaining:
        print(__doc__)
        print("Additional wrapper flags: --base-compose PATH, --title TEXT, --labels REFERENCE COMPARISON\n")
    sys.argv = [sys.argv[0], *remaining]
    base.main()


if __name__ == "__main__":
    main()
