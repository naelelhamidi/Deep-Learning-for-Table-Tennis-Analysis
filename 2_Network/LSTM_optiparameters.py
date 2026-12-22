"""Pass all the 2D trajectories of the dataset through the best network (no training).

The weights are those saved by LSTM_test_hyperparameters.py.
Usage: python LSTM_optiparameters.py
Output: predicted_trajectories.csv (true and predicted 3D trajectories). Column 'split': train / val / test;
        only the test trajectories, never seen by the network, measure its real accuracy.
"""
import numpy as np, pandas as pd, torch
from LSTM_test_hyperparameters import (DIR, N_FINAL, STATS, WEIGHTS, Reconstruction3D, all_ids, groups, split_ids,
                                       to_tensors)

OUTPUT = DIR / "predicted_trajectories.csv"

def load_network():
    """Saved network and its normalization statistics. The size of the network is read from the weights."""
    state = torch.load(WEIGHTS)
    model = Reconstruction3D(hidden=state["lstm.weight_ih_l0"].shape[0] // 4,       # 4 gates per hidden unit
                             n_layers=sum(k.startswith("lstm.weight_ih") and not k.endswith("reverse") for k in state),
                             bidirectional="lstm.weight_ih_l0_reverse" in state)
    model.load_state_dict(state); model.eval()
    d = np.load(STATS)
    return model, (d["mu_px"], d["sd_px"], d["mu_m"], d["sd_m"])

def predict(model, stats, ids):
    """Predicted 3D positions in meters, all the trajectories one after the other: (total number of images, 3)."""
    X, _, L = to_tensors(ids, stats)
    with torch.no_grad():
        pred = model(X, L).numpy() * stats[3] + stats[2]                            # back to meters
    return pred[np.arange(pred.shape[1])[None, :] < L.numpy()[:, None]]             # remove the padding

if __name__ == "__main__":
    model, stats = load_network()
    parts = dict(zip(("train", "val", "test"), split_ids(all_ids[:N_FINAL] if N_FINAL else all_ids)))
    label = {i: name for name, p in parts.items() for i in p}

    blocks = []
    for start in range(0, len(all_ids), 256):                                       # 256 trajectories at a time
        ids = all_ids[start:start + 256]
        table = pd.concat([groups[i] for i in ids])[["traj_id", "N", "x_m", "y_m", "z_m"]]
        table.insert(2, "split", [label.get(i, "unused") for i in table["traj_id"]])
        table[["x_pred", "y_pred", "z_pred"]] = predict(model, stats, ids).round(5)
        blocks.append(table)
    result = pd.concat(blocks)
    result.to_csv(OUTPUT, index=False)
    print(f"{len(all_ids)} trajectories -> {OUTPUT.name}")

    error = np.linalg.norm(result[["x_pred", "y_pred", "z_pred"]].values - result[["x_m", "y_m", "z_m"]].values, axis=1)
    print("Mean 3D error (cm):", (100 * pd.Series(error).groupby(result["split"].values).mean()).round(2).to_dict())
