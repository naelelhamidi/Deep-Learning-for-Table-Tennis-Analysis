"""Plot random trajectories of predicted_trajectories.csv: truth (blue) vs network (red).

The network itself is not used: run LSTM_optiparameters.py first if the CSV does not exist.
Outputs: Trajectories_comparison_1.png, Trajectories_comparison_2.png... (PER_FIGURE trajectories each)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parent
FILE = DIR / "predicted_trajectories.csv"
N_DRAWN = 10
SPLIT = "test"      # "test" (recommended: never seen by the network), "val", "train", or None for all
SEED = None         # None = different trajectories every time; an integer (e.g. 0) = always the same ones
PER_FIGURE = 5      # trajectories per figure

df = pd.read_csv(FILE)
candidates = df if SPLIT is None else df[df["split"] == SPLIT]
rng = np.random.default_rng(SEED)
chosen = rng.choice(candidates["traj_id"].unique(), size=N_DRAWN, replace=False)
print("Trajectories drawn (traj_id):", sorted(chosen.tolist()))

groups = {i: g.sort_values("N") for i, g in df[df["traj_id"].isin(chosen)].groupby("traj_id")}

def plot_page(indices, file):
    """One row per trajectory: 3D view, then x, y and z against the image number."""
    fig = plt.figure(figsize=(16, 4.5 * len(indices)))
    for r, i in enumerate(indices):
        g = groups[i]
        true = g[["x_m", "y_m", "z_m"]].values
        pred = g[["x_pred", "y_pred", "z_pred"]].values
        err = np.linalg.norm(pred - true, axis=1).mean() * 100            # mean 3D error (cm)

        ax = fig.add_subplot(len(indices), 4, 4 * r + 1, projection="3d")
        ax.plot(*true.T, "o-", color="tab:blue", ms=3, label="true")
        ax.plot(*pred.T, "x--", color="tab:red", ms=4, label="network")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.set_title(f"traj_id {i} ({len(g)} images, {g['split'].iloc[0]})\nmean 3D error: {err:.1f} cm", fontsize=10)
        ax.legend()
        for c, name in enumerate(("x", "y", "z")):
            a = fig.add_subplot(len(indices), 4, 4 * r + 2 + c)
            a.plot(true[:, c], "o-", color="tab:blue", ms=3, label="true")
            a.plot(pred[:, c], "x--", color="tab:red", ms=4, label="network")
            a.set_xlabel("image"); a.set_ylabel(f"{name} (m)"); a.set_title(name); a.grid(alpha=0.3)
            if c == 0: a.legend()
    fig.tight_layout(); fig.savefig(file, dpi=130)
    print("Figure saved:", file.name)

for p, start in enumerate(range(0, N_DRAWN, PER_FIGURE), start=1):
    plot_page(chosen[start:start + PER_FIGURE], DIR / f"Trajectories_comparison_{p}.png")
plt.show()
