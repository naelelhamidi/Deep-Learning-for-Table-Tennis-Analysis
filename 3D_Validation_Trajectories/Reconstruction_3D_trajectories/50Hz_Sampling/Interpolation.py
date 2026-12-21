"""Resample the 2D tracking of each camera at 50 Hz on a common time grid.

For each camera separately:
1. keep one row per real image (video frame) with its real capture time;
2. remove jumps to another ball (isolated images) and split the series where the tracking switches ball
   or loses the ball for a while;
3. split at racket hits (detected on both cameras: u changes direction), but not at table bounces,
   which are part of a shot as in the simulated training trajectories;
4. interpolate u(t) and v(t) linearly inside each segment and evaluate them at t_k = k / 50;
5. flag the trajectories of interest (shots towards the feeder), from the side where the feeder stood.
Grid times outside a segment are left as NaN.

Output columns: t, uA, vA, uB, vB, segA, segB (trajectory number in each camera),
interestA, interestB (True for the shots of interest, empty if the feeder side is not filled in).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent  # .../Reconstruction_3D_trajectories/50Hz_Sampling
IN_DIR = SCRIPT_DIR.parent / "real_timestamps_delivery" / "json_real_timestamps"
OUT_DIR = SCRIPT_DIR / "resampled_50Hz"
FPS = 50          # output frequency (Hz), same as the simulated training trajectories
MAX_GAP = 0.1     # a gap longer than this between two images splits the series (s)
JUMP = 300        # displacement between two consecutive images above which it is a jump (px)
MAX_RUN = 3       # a jump is isolated if the track resumes within this number of images
SPIKE = 100       # an image farther than this from both neighbours, which are close together, is removed (px)
HIT_W = 3         # images on each side used to check a change of direction of u
HIT_AMP = 25      # minimal motion of u on each side of a hit (px)
HIT_WIN = 0.06    # search window around a hit time to find the extremum in each camera (s)
MIN_DU = 100      # a trajectory must move at least this much along u to get a direction (px)

# Side of the table where the feeder (who sends the balls) stood, as seen in the image of camera A:
# "left" (small u) or "right" (large u). The shots of interest are the ones going towards the feeder.
# None = not filled in yet: every trajectory is kept and interestA / interestB are left empty.
FEEDER_SIDE = {
    "Slice_backhand": 'right',
    "Slice_1": 'right',
    "Slice_2": 'right',
    "Topspins": 'right',
    "Topspins backhand": 'right',
    "Sidespins": 'right',
    "Long_rally_1": 'right',
    "Long_rally_2": 'right',
}

def camera_series(data, cam):
    """One row per real image of a camera: capture time t (s, from t0) and pixel coords u, v."""
    k = 0 if cam == "A" else 1
    df = pd.DataFrame([{"frame": p[f"cam_{cam}"]["video_frame"], "t": p[f"cam_{cam}"]["t_real"],
                        "u": p["points_2d"][k][0], "v": p["points_2d"][k][1]} for p in data["positions"]])
    df = df.drop_duplicates("frame")  # same image used for several grid slots
    df = df.drop_duplicates("t")      # two images with the same timestamp: keep the first one
    return df.sort_values("t").reset_index(drop=True)

def clean_and_split(s, jump=JUMP, max_run=MAX_RUN, max_gap=MAX_GAP):
    """Drop isolated jumps and number the continuous segments (column 'seg')."""
    t, P = s["t"].to_numpy(), s[["u", "v"]].to_numpy()
    keep = np.ones(len(t), bool)
    seg = np.zeros(len(t), int)
    last, j, n = 0, 1, 0
    while j < len(t):
        if t[j] - t[last] > max_gap:
            n += 1                                            # long gap: new segment
        elif np.linalg.norm(P[j] - P[last]) > jump:
            back = next((k for k in range(j + 1, min(j + 1 + max_run, len(t)))
                         if t[k] - t[last] <= 2 * max_gap and np.linalg.norm(P[k] - P[last]) <= jump), None)
            if back is not None:                              # isolated jump: drop it, the track resumes
                keep[j:back] = False
                j = back
            else:
                n += 1                                        # switch to another ball: new segment
        seg[j] = n
        last, j = j, j + 1
    return s.assign(seg=seg)[keep].reset_index(drop=True)

def remove_spikes(s, d_min=SPIKE, ratio=0.5):
    """Remove single images far from both neighbours while the neighbours are close to each other."""
    P, seg = s[["u", "v"]].to_numpy(), s["seg"].to_numpy()
    keep = np.ones(len(P), bool)
    for j in range(1, len(P) - 1):
        a = np.linalg.norm(P[j] - P[j - 1])
        b = np.linalg.norm(P[j + 1] - P[j])
        c = np.linalg.norm(P[j + 1] - P[j - 1])
        if seg[j - 1] == seg[j] == seg[j + 1] and min(a, b) > d_min and c < ratio * min(a, b):
            keep[j] = False
    return s[keep].reset_index(drop=True)

def find_hits(s, w=HIT_W, amp=HIT_AMP):
    """Times of the images where u reaches a local extremum with a clear change of direction."""
    out = []
    for _, g in s.groupby("seg"):
        u, t = g["u"].to_numpy(), g["t"].to_numpy()
        for j in range(2, len(u) - 2):
            k = min(w, j, len(u) - 1 - j)                     # shorter window near the segment ends
            before, after = u[j] - u[j - k], u[j + k] - u[j]
            win = u[j - k:j + k + 1]
            if before * after < 0 and min(abs(before), abs(after)) > amp and u[j] in (win.max(), win.min()):
                out.append(t[j])
    return out

def merge_times(times, tol=MAX_GAP):
    """Merge hit times closer than tol (same hit seen by both cameras)."""
    groups = []
    for x in sorted(times):
        if groups and x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [float(np.mean(g)) for g in groups]

def split_at_hits(s, hit_times, win=HIT_WIN):
    """Start a new segment right after the image where u turns back, near each hit time."""
    t, u, seg = s["t"].to_numpy(), s["u"].to_numpy(), s["seg"].to_numpy()
    cut = np.zeros(len(t), bool)
    for h in hit_times:
        cand = [j for j in np.flatnonzero(np.abs(t - h) <= win)
                if 0 < j < len(t) - 1 and seg[j - 1] == seg[j] == seg[j + 1]
                and (u[j] - u[j - 1]) * (u[j + 1] - u[j]) < 0]
        if cand:
            j = min(cand, key=lambda j: abs(t[j] - h))
            cut[j + 1] = True
    new_seg = seg + np.cumsum(cut)
    return s.assign(seg=pd.Series(new_seg).rank(method="dense").astype(int).to_numpy() - 1)

def locate(t, seg, t_new):
    """Index i of the image just before each t_new, and whether t_new can be interpolated
    (between two images of the same segment, or exactly on an image)."""
    i = np.searchsorted(t, t_new, side="right") - 1
    exact = (i >= 0) & (t[np.clip(i, 0, len(t) - 1)] == t_new)
    inside = (i >= 0) & (i < len(t) - 1)
    i_c = np.clip(i, 0, len(t) - 2)
    valid = exact | (inside & (seg[i_c] == seg[i_c + 1]))
    return np.clip(i, 0, len(t) - 1), exact, valid

def interpolate(t, x, seg, t_new):
    """Piecewise linear interpolation of x(t) at times t_new, never across two segments."""
    t, x, seg, t_new = np.asarray(t), np.asarray(x), np.asarray(seg), np.asarray(t_new)
    i, exact, valid = locate(t, seg, t_new)
    i2 = np.clip(i, 0, len(t) - 2)
    lam = (t_new - t[i2]) / (t[i2 + 1] - t[i2])               # relative position in [0, 1]
    x_new = (1 - lam) * x[i2] + lam * x[i2 + 1]
    x_new[exact] = x[i[exact]]
    x_new[~valid] = np.nan
    return x_new

def grid_segments(t, seg, t_new):
    """Segment number of each grid time (<NA> where there is no interpolated value)."""
    t, seg = np.asarray(t), np.asarray(seg)
    i, _, valid = locate(t, seg, np.asarray(t_new))
    out = pd.array(seg[i], dtype="Int64")
    out[~valid] = pd.NA
    return out

def shots_of_interest(s, cam, side, min_du=MIN_DU):
    """{segment: True / False}: does the trajectory go towards the feeder?
    In camera A the feeder is on the side given by `side`; camera B faces A, so its u axis is reversed."""
    towards = 1 if side == "right" else -1          # sign of the motion along u in camera A
    if cam == "B":
        towards = -towards
    out = {}
    for sid, g in s.groupby("seg"):
        du = g["u"].iloc[-1] - g["u"].iloc[0]
        out[sid] = bool(abs(du) >= min_du and du * towards > 0)
    return out

def prepare_series(data):
    """Clean both cameras, then split them at the hits seen on either camera."""
    series = {cam: remove_spikes(clean_and_split(camera_series(data, cam))) for cam in ("A", "B")}
    hits = merge_times(find_hits(series["A"]) + find_hits(series["B"]))
    return {cam: split_at_hits(s, hits) for cam, s in series.items()}, hits

def resample_file(path, fps=FPS, side=None):
    """Resample both cameras of a tracking file on the common grid t_k = k / fps (t from t0)."""
    if side not in (None, "left", "right"):
        raise ValueError(f"feeder side must be 'left', 'right' or None, not {side!r}")
    with open(path) as f:
        data = json.load(f)
    series, hits = prepare_series(data)
    t_min = min(s["t"].iloc[0] for s in series.values())
    t_max = max(s["t"].iloc[-1] for s in series.values())
    t_grid = np.arange(np.ceil(t_min * fps), np.floor(t_max * fps) + 1) / fps
    out = pd.DataFrame({"t": t_grid})
    for cam, s in series.items():
        out[f"u{cam}"] = interpolate(s["t"], s["u"], s["seg"], t_grid)
        out[f"v{cam}"] = interpolate(s["t"], s["v"], s["seg"], t_grid)
    for cam, s in series.items():
        seg = grid_segments(s["t"], s["seg"], t_grid)
        out[f"seg{cam}"] = seg
        if side is None:
            out[f"interest{cam}"] = pd.array([pd.NA] * len(out), dtype="boolean")
        else:
            flags = shots_of_interest(s, cam, side)
            out[f"interest{cam}"] = pd.array([flags[x] if x is not pd.NA else False for x in seg], dtype="boolean")
    return out, hits

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    for path in sorted(IN_DIR.glob("*.json")):
        name = path.stem.removesuffix("_RT")          # tracking file name (files may end with _RT)
        side = FEEDER_SIDE.get(name)
        if side is None:
            print(f"{name}: feeder side not filled in FEEDER_SIDE, every trajectory is kept")
        out, hits = resample_file(path, side=side)
        out.to_csv(OUT_DIR / f"{path.stem}_50Hz.csv", index=False)
        both = out[["uA", "uB"]].notna().all(axis=1).sum()
        n_int = out.loc[out["interestA"].fillna(False).astype(bool), "segA"].nunique()
        print(f"{path.stem}: {len(out)} grid times, {both} with both cameras, {len(hits)} hits inside tracked segments, "
              f"{n_int} trajectories of interest in camera A")