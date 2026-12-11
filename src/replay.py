"""Verify the published decisions from per-image score files. No images or GPU are needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = {"train":"2db7d455afb8dcbca898ea19a00f1f90c091734efdbba89e22aaf24056da243f",
          "val":"6c758477604b7057a0fd990d7f6327b63b99a6725aac11a6a9d0174a7fdd8f0b",
          "test":"de22dec83d350cac3b3e4ca8e285cb6733c81ab94bf5bcf9213a567993402452"}


def select(group, policy, budget):
    c = group.fine_bytes.to_numpy()
    if policy == "oracle":
        possible = (group.preview_pred != group.label) & (group.fine_pred == group.label)
        indices = sorted(np.flatnonzero(possible), key=lambda j: c[j])
    elif policy == "smallest":
        indices = sorted(range(len(c)), key=lambda j: c[j])
    else:
        col = {"random":"random_rank", "uncertainty":"uncertainty", "entropy_byte":"entropy",
               "error_byte":"error_score", "gain":"gain_score", "gain_byte":"gain_score"}[policy]
        v = group[col].to_numpy()
        if policy.endswith("_byte"):
            v = v / c
        indices = sorted(range(len(c)), key=lambda j: -v[j])
    cap = int(c.sum()) * int(budget) // 100
    spent = 0
    selected = np.zeros(len(c), dtype=bool)
    for j in indices:
        if spent + c[j] <= cap:
            selected[j] = True
            spent += int(c[j])
    return selected, spent, cap


def replay(root):
    reports = {}
    for dataset in ("eurosat", "ucmerced"):
        base = root / dataset
        manifest = pd.read_csv(base / "manifest.csv.gz")
        info = json.loads((base / "data.json").read_text())
        assert manifest.id.is_unique and manifest.pixel_sha256.is_unique
        assert info["counts"] == manifest.split.value_counts().to_dict()
        if dataset == "eurosat":
            assert info["split_sha256"] == SPLITS
        table = pd.read_csv(base / "batches.csv.gz").set_index(["seed","batch","budget","policy"])
        totals = pd.read_csv(base / "metrics.csv").set_index(["seed","budget","policy"])
        assert len(totals) == 3 * 3 * 8 and totals.index.is_unique and table.index.is_unique
        fields = ["n","preview_correct","fine_correct","correct","repairs","harms","selected","preview_bytes",
                  "fine_pool","cap","used","total_bytes"]
        rolled = table[fields].groupby(level=["seed","budget","policy"]).sum().sort_index()
        pd.testing.assert_frame_equal(rolled, totals[fields].sort_index(), check_dtype=False)
        primary = pd.read_csv(base / "primary-choices.csv.gz").groupby(["seed","batch","policy"]).id.agg(set)
        aggregate = []
        nchecked = 0
        for seed in [17, 31, 53]:
            scores = pd.read_csv(base / f"seed{seed}/test-scores.csv.gz", float_precision="round_trip")
            assert set(scores.id) == set(manifest.loc[manifest.split == "test","id"])
            scores = scores.reset_index(drop=True)
            assert scores.id.is_unique
            hashed = [hashlib.sha256(("batch-v1/"+h).encode()).hexdigest() for h in scores.pixel_sha256]
            assert hashed == sorted(hashed) and (scores.batch.to_numpy() == np.arange(len(scores))//64).all()
            held = np.flatnonzero(manifest.split != "train")
            for view in ["preview", "fine"]:
                raw = np.load(base / f"seed{seed}/{view}.npz")
                assert np.array_equal(raw["row"], held)
                prob = raw["prob"]
                assert np.allclose(prob.sum(1), 1, atol=2e-6) and np.isfinite(prob).all()
                pred = pd.Series(prob.argmax(1), index=manifest.id.iloc[held])
                assert np.array_equal(pred.loc[scores.id].to_numpy(), scores[f"{view}_pred"].to_numpy())
            for batch, g in scores.groupby("batch"):
                pc, fc = (g.preview_pred == g.label).to_numpy(), (g.fine_pred == g.label).to_numpy()
                for budget in (10, 25, 50):
                    bound = table.loc[(seed, batch, budget, "oracle"),"correct"]
                    for policy in ("random","smallest","uncertainty","entropy_byte","error_byte","gain","gain_byte","oracle"):
                        s, spent, cap = select(g, policy, budget)
                        fin = np.where(s, fc, pc)
                        repairs, harms = int((s & ~pc & fc).sum()), int((s & pc & ~fc).sum())
                        pb, pool = int((g.preview_bytes+4).sum()), int(g.fine_bytes.sum())
                        expected = [len(g), pc.sum(), fc.sum(), fin.sum(), repairs, harms, s.sum(), pb, pool, cap, spent, pb+spent]
                        got = table.loc[(seed,batch,budget,policy),fields].to_numpy(dtype=np.int64)
                        assert np.array_equal(expected, got), (dataset,seed,batch,budget,policy,expected,got)
                        assert spent <= cap and fin.sum() <= bound
                        if budget == 25 and policy in ("error_byte", "gain_byte"):
                            assert set(g.id.to_numpy()[s]) == primary.get((seed,batch,policy), set())
                            for label in np.unique(g.label):
                                mask = g.label.to_numpy() == label
                                aggregate.append((seed,label,policy,mask.sum(),pc[mask].sum(),
                                                  fin[mask].sum(),s[mask].sum(),(s & ~pc & fc & mask).sum(),
                                                  (s & pc & ~fc & mask).sum()))
                        nchecked += 1
        keys = ["seed","label","policy"]
        metrics = ["n","preview_correct","correct","selected","repairs","harms"]
        cls = pd.DataFrame(aggregate, columns=keys+metrics).groupby(keys).sum().sort_index()
        exported = pd.read_csv(base / "classes.csv").set_index(keys)[metrics].sort_index()
        pd.testing.assert_frame_equal(cls, exported, check_dtype=False)
        assert nchecked == len(table)
        reports[dataset] = {"policy_seed_budget_cells":len(totals),"batch_decisions":nchecked,
                            "unique_test_images":int(info["counts"]["test"]),"status":"PASS"}
    print(json.dumps(reports, indent=2))
    return reports


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    replay(args.results)
