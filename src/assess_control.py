"""Independently check the single-stream control and report the matched ceilings."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(root):
    all_rows, detail, costs_table = [], {}, []
    for dataset in ["eurosat","ucmerced"]:
        base=root/dataset
        control=base/"single-stream"
        data=pd.read_csv(base/"seed17"/"test-scores.csv.gz")
        cost=pd.read_csv(control/"costs.csv.gz").set_index("id").loc[data.id]
        scales=np.asarray([int(s) for s in cost.columns])
        orig=pd.read_csv(base/"batches.csv.gz").query("policy=='gain_byte'")
        single=pd.read_csv(control/"batches.csv.gz")
        seen=single.set_index(["seed","batch","budget"]).sort_index()
        assert seen.index.is_unique and len(seen)==len(orig)
        rows=[]
        for seed in [17,31,53]:
            pred=pd.read_csv(control/f"seed{seed}-predictions.csv.gz").set_index("id").loc[data.id]
            for batch,g in data.groupby("batch"):
                sz=cost.loc[g.id].sum(0).to_numpy()
                for b in [10,25,50]:
                    ceiling=int((g.preview_bytes+4).sum())+int(g.fine_bytes.sum())*b//100
                    k=np.flatnonzero(sz<=ceiling)[-1]
                    row=seen.loc[(seed,batch,b)]
                    assert (row.side,row.used,row.cap)==(scales[k],sz[k],ceiling)
                    correct=int((g.label.to_numpy()==pred.loc[g.id,str(scales[k])].to_numpy()).sum())
                    assert row.correct==correct and row.n==len(g)
                    rows.append((seed,batch,b,len(g),sz[k],ceiling,correct))
        derived=pd.DataFrame(rows,columns=["seed","batch","budget","n","used","cap","correct"])
        summed=derived.groupby(["seed","budget"])[["n","used","cap","correct"]].sum().sort_index()
        printed=pd.read_csv(control/"metrics.csv").set_index(["seed","budget"]).sort_index()
        assert np.array_equal(summed.to_numpy(),printed[summed.columns].to_numpy())
        detail[dataset]={}
        for b in [10,25,50]:
            subset=printed.xs(b,level="budget")
            q=orig[orig.budget==b]
            compare=q.groupby("seed")[["correct","n","total_bytes"]].sum()
            two_bytes=float((compare.total_bytes/compare.n).mean())
            two_acc=float((100*compare.correct/compare.n).mean())
            acc=(100*subset.correct/subset.n)
            share=(subset.used/subset.cap)
            levels=single[(single.seed==17)&(single.budget==b)].side.value_counts().sort_index().to_dict()
            d=dict(seed_accuracy=acc.tolist(),single_accuracy=float(acc.mean()),two_accuracy=two_acc,
                   single_bytes=float((subset.used/subset.n).mean()),two_bytes=two_bytes,
                   cap_per_scene=float((subset.cap/subset.n).mean()),uniform_sides={int(k):int(v) for k,v in levels.items()},
                   utilization=float(share.mean()),batches=len(q)//3)
            detail[dataset][b]=d
            label="EuroSAT" if dataset=="eurosat" else "UC Merced"
            all_rows.append([label if b==10 else "",str(b),f'{two_acc:.2f}',f'{acc.mean():.2f}',
                             f'{two_bytes:,.0f}',f'{d["single_bytes"]:,.0f}'])
            costs_table.append([label if b==10 else "",str(b)]+[f"{x:.2f}" for x in acc]+
                              [f'{d["cap_per_scene"]:,.1f}',f'{100*d["utilization"]:.1f}'])
    out=root/"report"
    out.mkdir(exist_ok=True)
    (out/"uniform-summary.json").write_text(json.dumps(detail,indent=2)+"\n")
    for name, rows in [("uniform-rows",all_rows),("uniform-seed-rows",costs_table)]:
        (out/(name+".tex")).write_text("\n".join(" & ".join(r)+r" \\" for r in rows)+"\n")
    for ds,summary in detail.items():
        print(ds, "25%",json.dumps(summary[25]))
    print("PASS: per-batch caps, sides, bytes, predictions and totals")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    run(p.parse_args().results)
