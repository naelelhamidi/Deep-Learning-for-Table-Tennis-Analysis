"""Search for the best hyperparameters, then training of the best network, the only one whose weights are saved.

Input: 2D trajectory (x_px, y_px), one point per image. Output: 3D trajectory (x_m, y_m, z_m).

Usage: python LSTM_test_hyperparameters.py [baselines] [sanity] [tests] [random] [final]
  baselines, sanity   checks made before the search
  tests, random       train the different networks on N_TESTS trajectories and compare them
  final               train the best one on all the trajectories and save it (REPLACES the saved weights);
                      without tests or random, the network trained is SELECTED
Without argument: tests and final.
Outputs: Weights_trained_BiLSTM.pt (weights), normalisation.npz (needed to use the weights),
         hyperparameters_results.csv (all the networks compared, best first)
"""
import copy, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import TensorDataset, DataLoader

DIR = Path(__file__).resolve().parent
CSV = DIR / "dataset_trajectoires.csv"
WEIGHTS, STATS = DIR / "Weights_trained_BiLSTM.pt", DIR / "normalisation.npz"
RESULTS = DIR / "hyperparameters_results.csv"

N_TESTS = 2000                                       # trajectories used to compare the networks (faster)
N_FINAL = None                                       # trajectories used for the final training (None = all)
SELECTED = dict(hidden=64, n_layers=2, lr=3e-3)      # network selected so far, starting point of the tests


# ---------------------------------------------------------------- DATA
df = pd.read_csv(CSV)
groups = {i: g.sort_values("N") for i, g in df.groupby("traj_id")}   # one DataFrame per trajectory
T_MAX = max(len(g) for g in groups.values())                         # 83 images at most

all_ids = np.array(list(groups.keys()))
np.random.RandomState(0).shuffle(all_ids)                            # always the same order, hence the same split

def split_ids(ids):
    """70 % training / 15 % validation / 15 % test. A trajectory is never cut between two sets."""
    n = len(ids); n_train, n_val = int(0.70 * n), int(0.15 * n)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]

def compute_stats(train_ids):
    """Means and standard deviations used for the normalization (training set only)."""
    px = np.concatenate([groups[i][["x_px", "y_px"]].values for i in train_ids])
    m  = np.concatenate([groups[i][["x_m", "y_m", "z_m"]].values for i in train_ids])
    return px.mean(0), px.std(0), m.mean(0), m.std(0)

def to_tensors(ids, stats):
    """Normalized inputs, targets and lengths of the given trajectories."""
    mu_px, sd_px, mu_m, sd_m = stats
    X = np.zeros((len(ids), T_MAX, 2), dtype=np.float32)   # inputs (n, T_MAX, 2), padded with zeros
    Y = np.zeros((len(ids), T_MAX, 3), dtype=np.float32)   # targets (n, T_MAX, 3)
    L = np.zeros(len(ids), dtype=np.int64)                 # real length of each trajectory
    for k, i in enumerate(ids):
        g = groups[i]; T = len(g)
        X[k, :T] = (g[["x_px", "y_px"]].values - mu_px) / sd_px
        Y[k, :T] = (g[["x_m", "y_m", "z_m"]].values - mu_m) / sd_m
        L[k] = T
    return torch.tensor(X), torch.tensor(Y), torch.tensor(L)

def make_loaders(n_traj=None, batch_size=32):
    """Training, validation and test loaders, and normalization statistics (n_traj=None: all trajectories)."""
    parts = split_ids(all_ids[:n_traj] if n_traj else all_ids)
    stats = compute_stats(parts[0])
    loaders = []
    for part, shuffle in zip(parts, (True, False, False)):
        loaders.append(DataLoader(TensorDataset(*to_tensors(part, stats)),
                                  batch_size=batch_size if shuffle else 128, shuffle=shuffle))
    return (*loaders, stats)


# ---------------------------------------------------------------- NETWORK
class Reconstruction3D(nn.Module):
    """LSTM followed by a linear layer: (batch, T, 2) -> (batch, T, 3)."""
    def __init__(self, n_features=2, hidden=64, n_layers=2, dropout=0.0, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, num_layers=n_layers,
                            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
                            bidirectional=bidirectional)
        self.tete = nn.Linear(hidden * (2 if bidirectional else 1), 3)   # do not rename: name used in the .pt file

    def forward(self, x, lengths):                       # x: (batch, T_MAX, 2)
        T = x.shape[1]
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.tete(out)                            # (batch, T_MAX, 3)


# ---------------------------------------------------------------- TRAINING AND EVALUATION
def masked_loss(pred, y, lengths):
    """Mean squared error on the real images only (the padding is ignored)."""
    mask = (torch.arange(y.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)   # (batch, T_MAX, 1)
    return (((pred - y) ** 2) * mask).sum() / (mask.sum() * y.shape[2])

def evaluate(model, loader):
    """Mean loss over a data set."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for xb, yb, lb in loader:
            total += masked_loss(model(xb, lb), yb, lb).item() * lb.sum().item()
            n += lb.sum().item()
    return total / n

def train(model, train_loader, val_loader, epochs=100, lr=3e-3, patience=10, clip=1.0, weight_decay=0.0,
          print_every=1):
    """Train with early stopping, then restore the best model on the validation set. Returns the losses.
    print_every: epochs between two displays (0 = none)."""
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, waiting, best_state = float("inf"), 0, None
    history = {"train": [], "val": []}

    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb, lb in train_loader:
            optim.zero_grad()
            loss = masked_loss(model(xb, lb), yb, lb)           # 1) prediction and 2) loss
            loss.backward()                                     # 3) gradients
            nn.utils.clip_grad_norm_(model.parameters(), clip)  # prevents exploding gradients
            optim.step()                                        # 4) update
            total += loss.item() * lb.sum().item(); n += lb.sum().item()

        l_train, l_val = total / n, evaluate(model, val_loader)
        history["train"].append(l_train); history["val"].append(l_val)

        if l_val < best:
            best, waiting, best_state = l_val, 0, copy.deepcopy(model.state_dict())
        else:
            waiting += 1
            if waiting >= patience:
                if print_every: print(f"Early stopping at epoch {epoch}")
                break
        if print_every and epoch % print_every == 0:
            print(f"epoch {epoch:3d} | train {l_train:.4f} | val {l_val:.4f}", flush=True)

    model.load_state_dict(best_state)
    return history

def rmse_cm(model, loader, stats):
    """Root mean squared error in cm, for x, y and z."""
    sd_m = torch.tensor(stats[3], dtype=torch.float32)
    model.eval(); se, n = torch.zeros(3), 0
    with torch.no_grad():
        for xb, yb, lb in loader:
            mask = (torch.arange(yb.shape[1])[None, :] < lb[:, None]).unsqueeze(-1)
            se += ((((model(xb, lb) - yb) * sd_m) ** 2) * mask).sum((0, 1)); n += mask.sum().item()
    return ((se / n).sqrt() * 100).numpy()


# ---------------------------------------------------------------- SEARCH FOR THE HYPERPARAMETERS
class Memoryless(nn.Module):
    """Baseline: feedforward network that processes each point on its own."""
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
    def forward(self, x, lengths):
        return self.net(x)

def step_baselines():
    tr, va, te, stats = make_loaders(N_TESTS)
    print("Always predict the mean: ~1.000 (by construction)")
    m = Memoryless(); train(m, tr, va, epochs=60, lr=1e-3, patience=15, print_every=0)
    print(f"Network without memory: {evaluate(m, va):.4f} | RMSE cm = {rmse_cm(m, va, stats).round(1)}")

def step_sanity():
    """Overfit a single batch: the loss must tend to 0, otherwise there is a bug."""
    tr, va, te, stats = make_loaders(N_TESTS)
    xb, yb, lb = next(iter(tr))
    model = Reconstruction3D(hidden=64, n_layers=2)
    optim = torch.optim.Adam(model.parameters(), lr=3e-3)
    for it in range(301):
        optim.zero_grad(); loss = masked_loss(model(xb, lb), yb, lb); loss.backward(); optim.step()
        if it % 100 == 0: print(f"it {it:3d} | loss {loss.item():.5f}")

def trial(cfg, n_traj=N_TESTS, epochs=40, patience=8):
    """Train one configuration. Returns (best val. loss, train. loss at that epoch, RMSE in cm, duration in s)."""
    tr, va, te, stats = make_loaders(n_traj, batch_size=cfg.get("batch", 32))
    m = Reconstruction3D(hidden=cfg["hidden"], n_layers=cfg["n_layers"],
                         dropout=cfg.get("dropout", 0.0), bidirectional=cfg.get("bi", True))
    t0 = time.time()
    h = train(m, tr, va, epochs=epochs, lr=cfg["lr"], patience=patience,
              weight_decay=cfg.get("wd", 0.0), print_every=0)
    return min(h["val"]), h["train"][int(np.argmin(h["val"]))], rmse_cm(m, va, stats), time.time() - t0

def show(name, r):
    print(f"{name:34s} val {r[0]:.4f} | train {r[1]:.4f} | RMSE cm {r[2].round(1)} | {r[3]:.0f}s", flush=True)

def step_tests():
    """Change one hyperparameter at a time. Returns the list of (configuration, result of trial)."""
    results = []
    def test(name, **changes):
        cfg = {**SELECTED, **changes}
        r = trial(cfg); results.append((cfg, r)); show(name, r)

    print("=== Direction of the network ===")
    for bi in (False, True):
        test(f"bidirectional={bi}", bi=bi)
    print("=== Learning rate ===")
    for lr in (3e-4, 1e-3, 3e-3, 1e-2):
        test(f"lr={lr}", lr=lr)
    print("=== Capacity: layers x hidden units ===")
    for n_layers in (1, 2, 3):
        for hidden in (32, 64, 128):
            test(f"layers={n_layers} hidden={hidden}", n_layers=n_layers, hidden=hidden)
    return results

def step_random_search(n_trials=8):
    """Random configurations around the best values. Returns the list of (configuration, result of trial)."""
    results = []
    for _ in range(n_trials):
        cfg = {"hidden": random.choice([64, 128]), "n_layers": random.choice([2, 3]),
               "lr": 10 ** random.uniform(-3.5, -2), "dropout": random.choice([0.0, 0.1])}
        r = trial(cfg); results.append((cfg, r)); show(str(cfg), r)
    return results

def rank(results):
    """Display and save all the results, from the lowest validation loss to the highest. Returns the best configuration."""
    results = sorted(results, key=lambda r: r[1][0])
    table = pd.DataFrame([{
        "layers": cfg["n_layers"], "hidden": cfg["hidden"], "bidirectional": cfg.get("bi", True), "lr": cfg["lr"],
        "dropout": cfg.get("dropout", 0.0), "val_loss": val, "train_loss": tr,
        "rmse_x_cm": float(rmse[0]), "rmse_y_cm": float(rmse[1]), "rmse_z_cm": float(rmse[2]), "duration_s": duration,
    } for cfg, (val, tr, rmse, duration) in results], index=range(1, len(results) + 1))
    table = table.round({"lr": 6, "val_loss": 5, "train_loss": 5, "rmse_x_cm": 2, "rmse_y_cm": 2, "rmse_z_cm": 2,
                         "duration_s": 0})
    print("=== Ranking (selection: lowest validation loss) ===")
    print(table.to_string())
    table.to_csv(RESULTS, index_label="rank")
    print("Saved:", RESULTS.name)
    return results[0][0]

def step_final(cfg):
    """Train one configuration on all the trajectories and save its weights."""
    torch.manual_seed(0); np.random.seed(0)          # same result whatever was run before
    train_loader, val_loader, test_loader, stats = make_loaders(N_FINAL, batch_size=cfg.get("batch", 32))
    model = Reconstruction3D(hidden=cfg["hidden"], n_layers=cfg["n_layers"],
                             dropout=cfg.get("dropout", 0.0), bidirectional=cfg.get("bi", True))
    t0 = time.time()
    train(model, train_loader, val_loader, epochs=100, lr=cfg["lr"], patience=10,
          weight_decay=cfg.get("wd", 0.0))
    print(f"Training time: {(time.time() - t0) / 60:.1f} min")
    print("Test MSE (normalized):", round(evaluate(model, test_loader), 5))   # the test set is used only ONCE
    print("Test RMSE in cm (x, y, z):", rmse_cm(model, test_loader, stats).round(2))
    torch.save(model.state_dict(), WEIGHTS)
    np.savez(STATS, mu_px=stats[0], sd_px=stats[1], mu_m=stats[2], sd_m=stats[3])
    print("Saved:", WEIGHTS.name, "and", STATS.name)

if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    steps = sys.argv[1:] or ["tests", "final"]
    assert all(s in ("baselines", "sanity", "tests", "random", "final") for s in steps), __doc__
    results = []
    if "baselines" in steps: step_baselines()
    if "sanity" in steps: step_sanity()
    if "tests" in steps: results += step_tests()
    if "random" in steps: results += step_random_search()
    best = rank(results) if results else SELECTED
    if "final" in steps:
        print("=== Final training:", best, "===")
        step_final(best)
