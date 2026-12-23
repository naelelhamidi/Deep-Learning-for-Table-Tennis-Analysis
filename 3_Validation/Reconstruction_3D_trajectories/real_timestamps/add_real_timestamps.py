"""Combine the ball positions of the tracking tool with the real capture time of the video images.

Inputs, for each recording: donnees/<name>.json (tracking tool export) and the two videos
donnees/All_videos/<name>_camA.mkv and <name>_camB.mkv. Output: csv_real_timestamps/<name>_RT.csv

The tracking tool puts both cameras on a 60 Hz grid starting at the later of the two first images, and for
each grid slot uses, in each camera, the image whose capture time is closest. The capture times are stored
in the videos (computer clock, the same for both cameras) and read with ffprobe (installed with ffmpeg).
This script finds the image used in each slot, and its real capture time.

Columns (one row per grid slot):
  slot, t_slot            slot number and its time on the 60 Hz grid of the tool (s)
  image_A, t_A, uA, vA    camera A: image number in the video (from 0), real capture time (s), ball position (px)
  image_B, t_B, uB, vB    same for camera B
  x_tool, y_tool, z_tool  3D position computed by the tool (imprecise, kept for comparison)
All times start at the beginning of the grid. The same image can be used in several consecutive slots.
"""
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "raw_data_tracking"
VIDEO_DIR = DATA_DIR / "All_videos"
OUT_DIR = SCRIPT_DIR / "csv_real_timestamps"
GRID_FPS = 60
NAMES = ["Slice_backhand", "Slice_1", "Slice_2", "Topspins", "Topspins_backhand", "Sidespins",
         "Long_rally_1", "Long_rally_2"]

def load_tracking_file(path):
    """Load a tracking tool export (invalid JSON) as a dict."""
    text = path.read_text(encoding="utf-8")
    text = text[text.index("{"):text.rindex("}")+1]  # strip "RECEIVED:" and trailing ": 4"
    text = re.sub(r'([{,])\s*([A-Za-z_]\w*)\s*:', r'\1"\2":', text)  # quote keys
    text = re.sub(r':\s*(?!true|false|null)([A-Za-z_]\w*)\s*([,}\]])', r':"\1"\2', text)  # quote string values
    return json.loads(text)

def image_times(video):
    """Capture time of each image of a video (Unix time, s)."""
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return np.array(out.split(), dtype=float)

def nearest_image(times, t):
    """Index of the image whose capture time is closest to each time t."""
    i = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
    return np.where(np.abs(times[i-1] - t) <= np.abs(times[i] - t), i - 1, i)

def rule_agreement(uv, image, slot):
    """Share of consecutive slots where 'new 2D position' == 'new image' (check of the grid rule)."""
    new_uv = np.any(uv[1:] != uv[:-1], axis=1)
    new_image = image[1:] != image[:-1]
    return (new_uv == new_image)[np.diff(slot) == 1].mean()

def build_table(name):
    """Table of one recording, and the agreement of the grid rule for each camera."""
    positions = load_tracking_file(DATA_DIR / f"{name}.json")["positions"]
    times = {cam: image_times(VIDEO_DIR / f"{name}_cam{cam}.mkv") for cam in ("A", "B")}
    t0 = max(times["A"][0], times["B"][0])  # start of the grid
    slot = np.array([p["frame"] for p in positions])
    df = pd.DataFrame({"slot": slot, "t_slot": [p["timestamp"] for p in positions]})
    agreement = {}
    for k, cam in enumerate(("A", "B")):
        uv = np.array([p["points_2d"][k] for p in positions])
        image = nearest_image(times[cam], t0 + slot / GRID_FPS)
        df[f"image_{cam}"] = image
        df[f"t_{cam}"] = (times[cam][image] - t0).round(6)
        df[f"u{cam}"], df[f"v{cam}"] = uv[:, 0], uv[:, 1]
        agreement[cam] = rule_agreement(uv, image, slot)
    for axis in "xyz":
        df[f"{axis}_tool"] = [p["position"][axis] for p in positions]
    return df, agreement

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    for name in NAMES:
        df, agreement = build_table(name)
        df.to_csv(OUT_DIR / f"{name}_RT.csv", index=False)
        print(f"{name}_RT.csv: {len(df)} rows | grid rule agreement A {agreement['A']:.1%}, B {agreement['B']:.1%}")
