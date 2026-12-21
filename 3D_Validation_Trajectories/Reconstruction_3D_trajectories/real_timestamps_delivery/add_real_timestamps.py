"""Add the real capture time of each camera image to the tracking tool's JSON exports with the new lines 'cam_A' and 'cam_B' in 'positions'

The tracking tool puts both cameras on a 60 Hz grid starting at the later of the two first video
frames, and for each grid slot uses, in each camera, the video frame whose timestamp is closest.
This script recovers that video frame and its real timestamp (from the *_pts.csv files) for every row.
"""
import json
import re
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "donnees"     
PTS_DIR = DATA_DIR / "All_videos"
OUT_DIR = SCRIPT_DIR / "json_real_timestamps"  
GRID_FPS = 60
# Tracking file -> recording (take), from the folders of Dataset_to_validate
TAKES = {
    "Slice_backhand": "stereo_20261215_150622_981800",
    "Slice_1": "stereo_20261215_150911_542800",
    "Slice_2": "stereo_20261215_151056_303700",
    "Topspins": "stereo_20261215_152433_390500",
    "Topspins backhand": "stereo_20261215_152756_457100",
    "Sidespins": "stereo_20261215_155441_364300",
    "Long_rally_1": "stereo_20261215_155737_199000",
    "Long_rally_2": "stereo_20261215_160243_009800",
}

def load_tracking_file(path):
    """Load a tracking tool export (invalid JSON) as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = text[text.index("{"):text.rindex("}")+1]  # strip "RECEIVED:" and trailing ": 4"
    text = re.sub(r'([{,])\s*([A-Za-z_]\w*)\s*:', r'\1"\2":', text)  # quote keys
    text = re.sub(r':\s*(?!true|false|null)([A-Za-z_]\w*)\s*([,}\]])', r':"\1"\2', text)  # quote string values
    return json.loads(text)

def nearest_frame_idx(pts, t):
    """Index of the video frame whose timestamp is closest to each time t."""
    i = np.clip(np.searchsorted(pts, t), 1, len(pts) - 1)
    return np.where(np.abs(pts[i-1] - t) <= np.abs(pts[i] - t), i - 1, i)

def rule_agreement(points, idx, frames):
    """Share of consecutive rows where 'new 2D value' == 'new video frame' (check of the grid rule)."""
    new_val = np.r_[True, np.any(points[1:] != points[:-1], axis=1)]
    new_frame = np.r_[True, idx[1:] != idx[:-1]]
    cons = np.r_[False, np.diff(frames) == 1]
    return float((new_val == new_frame)[cons].mean())

def process(name, take):
    data = load_tracking_file(DATA_DIR / f"{name}.json")
    pts = {cam: np.loadtxt(PTS_DIR / f"{take}_cam{k}_pts.csv") for cam, k in (("A", 0), ("B", 1))}
    t0 = max(pts["A"][0], pts["B"][0])  # grid origin (unix time, s)
    frames = np.array([p["frame"] for p in data["positions"]])
    t_grid = t0 + frames / GRID_FPS
    report = {}
    for k, cam in enumerate(("A", "B")):
        idx = nearest_frame_idx(pts[cam], t_grid)
        t_real = pts[cam][idx] - t0
        for p, i, t in zip(data["positions"], idx, t_real):
            p[f"cam_{cam}"] = {"video_frame": int(i), "t_real": round(float(t), 6)}
        points = np.array([p["points_2d"][k] for p in data["positions"]])
        report[cam] = rule_agreement(points, idx, frames)
    data.update({"source_file": f"{name}.json", "take": take, "cam_A_video": f"{take}_cam0.mkv",
                 "cam_B_video": f"{take}_cam1.mkv", "t0_unix": t0,
                 "time_note": "cam_X.t_real = capture time of the video frame used (s, from t0); timestamp = tool 60 Hz grid"})
    with open(OUT_DIR / f"{name}.json", "w") as f:
        json.dump(data, f)
    return report

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    for name, take in TAKES.items():
        r = process(name, take)
        print(f"{name}: {take} | grid rule agreement A {r['A']:.1%}, B {r['B']:.1%}")
