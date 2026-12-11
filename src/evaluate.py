"""Learn routing scores on calibration data, then replay label-blind whole-JPEG scheduling."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor


SEEDS = (17, 31, 53)
BUDGETS = (10, 25, 50)
POLICIES = ("random", "smallest", "uncertainty", "entropy_byte", "error_byte", "gain", "gain_byte", "oracle")
GZIP = {"method": "gzip", "mtime": 0}


def shuffle_key(namespace, hexdigest):
    return hashlib.sha256(f"{namespace}/{hexdigest}".encode()).hexdigest()


def features(prob, rgb, preview_bytes, fine_bytes):
    tops = np.sort(prob, axis=1)[:, -2:]
    entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(1) / np.log(prob.shape[1])
    pix = rgb.astype(np.float32) / 255.
    dx = np.abs(np.diff(pix, axis=2)).mean(axis=(1, 2, 3))
    dy = np.abs(np.diff(pix, axis=1)).mean(axis=(1, 2, 3))
    x = np.column_stack([prob, 1-tops[:, 1], tops[:, 1]-tops[:, 0], entropy, dx, dy,
                         np.log(preview_bytes), np.log(fine_bytes)])
    return x, entropy


def fit_score(xcal, ycal, xtest):
    reg = HistGradientBoostingRegressor(loss="squared_error", max_iter=60, max_leaf_nodes=7,
                                       min_samples_leaf=20, learning_rate=.06,
                                       l2_regularization=5., early_stopping=False, random_state=734)
    return reg.fit(xcal, ycal).predict(xtest)


def pack(order, cost, cap):
    chosen = []
    remaining = int(cap)
    for j in order:
        if cost[j] <= remaining:
            chosen.append(int(j))
            remaining -= int(cost[j])
    return np.asarray(chosen, dtype=int)


def batch_rows(df, dataset, seed):
    rows, classes, choices = [], [], []
    for batch, g in df.groupby("batch", sort=True):
        cost = g.fine_bytes.to_numpy(dtype=np.int64)
        n = len(g)
        yp, yf, y = (g[k].to_numpy() for k in ("preview_pred", "fine_pred", "label"))
        pc, fc = yp == y, yf == y
        repair, harm = (~pc) & fc, pc & (~fc)
        score = {
            "random": g.random_rank.to_numpy(dtype=float),
            "smallest": -cost,
            "uncertainty": g.uncertainty.to_numpy(),
            "entropy_byte": g.entropy.to_numpy() / cost,
            "error_byte": g.error_score.to_numpy() / cost,
            "gain": g.gain_score.to_numpy(),
            "gain_byte": g.gain_score.to_numpy() / cost,
        }
        orders = {k: np.argsort(-v, kind="stable") for k, v in score.items()}
        cheap = np.argsort(cost, kind="stable")
        orders["oracle"] = cheap[repair[cheap]]
        pbytes = int((g.preview_bytes + 4).sum())
        for budget in BUDGETS:
            cap = int(cost.sum()) * budget // 100
            for policy, order in orders.items():
                ix = pack(order, cost, cap)
                accept = np.zeros(n, dtype=bool)
                accept[ix] = True
                final = np.where(accept, fc, pc)
                repairs = int((accept & repair).sum())
                harms = int((accept & harm).sum())
                selected_bytes = int(cost[ix].sum())
                assert selected_bytes <= cap and int(final.sum()) == int(pc.sum()) + repairs - harms
                rows.append(dict(dataset=dataset, seed=seed, batch=batch, budget=budget, policy=policy,
                                 n=n, preview_correct=int(pc.sum()), fine_correct=int(fc.sum()),
                                 correct=int(final.sum()), repairs=repairs, harms=harms, selected=len(ix),
                                 preview_bytes=pbytes, fine_pool=int(cost.sum()), cap=cap,
                                 used=selected_bytes, total_bytes=pbytes+selected_bytes))
                if budget == 25 and policy in ("error_byte", "gain_byte"):
                    choices.extend((dataset, seed, ident, int(batch), policy) for ident in g.id.to_numpy()[ix])
                    for label in np.unique(y):
                        mask = y == label
                        classes.append(dict(dataset=dataset, seed=seed, label=label, policy=policy,
                                            n=int(mask.sum()), preview_correct=int(pc[mask].sum()),
                                            correct=int(final[mask].sum()), selected=int(accept[mask].sum()),
                                            repairs=int((accept & repair & mask).sum()), harms=int((accept & harm & mask).sum())))
    return rows, classes, choices


def run(dataset, root, cache):
    base = root / dataset
    manifest = pd.read_csv(base / "manifest.csv.gz")
    pixels = np.load(cache / dataset / "preview.npy", mmap_mode="r")
    all_rows, all_classes, all_choices = [], [], []
    for seed in SEEDS:
        runpath = base / f"seed{seed}"
        p, f = (np.load(runpath / f"{name}.npz") for name in ("preview", "fine"))
        held = np.flatnonzero(manifest.split != "train")
        assert np.array_equal(held, p["row"]) and np.array_equal(held, f["row"])
        m = manifest.iloc[held].reset_index(drop=True)
        prob, fine = p["prob"], f["prob"]
        assert np.isfinite(prob).all() and np.isfinite(fine).all()
        yp, yf, y = prob.argmax(1), fine.argmax(1), m.label.to_numpy()
        cal, test = (m.split == "cal").to_numpy(), (m.split == "test").to_numpy()
        x, entropy = features(prob, pixels[held], m.preview_bytes, m.fine_bytes)
        pc, fc = (yp[cal] == y[cal]).astype(int), (yf[cal] == y[cal]).astype(int)
        df = m.loc[test, ["id", "pixel_sha256", "label", "preview_bytes", "fine_bytes"]].copy()
        df["preview_pred"], df["fine_pred"] = yp[test], yf[test]
        df["uncertainty"], df["entropy"] = 1-prob[test].max(1), entropy[test]
        df["error_score"] = fit_score(x[cal], 1-pc, x[test])
        df["gain_score"] = fit_score(x[cal], fc-pc, x[test])
        df["batch_order"] = [shuffle_key("batch-v1", h) for h in df.pixel_sha256]
        df = df.sort_values("batch_order").reset_index(drop=True)
        df["batch"] = np.arange(len(df)) // 64
        # A separate hash stream prevents random priority from tracking group order.
        random_hash = [shuffle_key("random-policy-v1", h) for h in df.pixel_sha256]
        df["random_rank"] = np.argsort(np.argsort(random_hash))
        rows, classes, choices = batch_rows(df, dataset, seed)
        all_rows.extend(rows)
        all_classes.extend(classes)
        all_choices.extend(choices)
        df.drop(columns="batch_order").to_csv(runpath / "test-scores.csv.gz", index=False,
                                               compression=GZIP, float_format="%.17g")
    groups = pd.DataFrame(all_rows)
    groups.to_csv(base / "batches.csv.gz", index=False, compression=GZIP)
    keys = ["dataset", "seed", "budget", "policy"]
    totals = groups.drop(columns="batch").groupby(keys, as_index=False).sum(numeric_only=True)
    totals["accuracy"] = totals.correct / totals.n
    totals["utilization"] = totals.used / totals.cap
    totals.to_csv(base / "metrics.csv", index=False)
    (pd.DataFrame(all_classes).groupby(["dataset","seed","label","policy"],as_index=False)
     .sum(numeric_only=True).to_csv(base / "classes.csv", index=False))
    pd.DataFrame(all_choices, columns=["dataset","seed","id","batch","policy"]).to_csv(
        base / "primary-choices.csv.gz", index=False, compression=GZIP)
    (base / "eval.json").write_text(json.dumps(dict(sklearn=sklearn.__version__, pandas=pd.__version__,
        file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+"\n")
    print(dataset, len(totals), "seed/budget/policy cells", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=["eurosat", "ucmerced"])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()
    run(args.dataset, args.results, args.cache)
