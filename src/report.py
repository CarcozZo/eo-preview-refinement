"""Generate paper figures, LaTeX table bodies, and fixed-design paired intervals."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {"random":"Random", "smallest":"Smallest file", "uncertainty":"MSP uncertainty",
         "entropy_byte":"Entropy/byte", "error_byte":"Error/byte", "gain":"Gain",
         "gain_byte":"Gain/byte", "oracle":"Hindsight bound"}
DATA = {"eurosat":"EuroSAT", "ucmerced":"UC Merced"}
BUDGETS = [10,25,50]
SEEDS = [17,31,53]


def interval(batch, budget):
    sub = batch.loc[batch.budget == budget]
    grid = sub.pivot(index="batch", columns=["seed","policy"], values="correct")
    d = np.column_stack([grid[s,"gain_byte"]-grid[s,"error_byte"] for s in SEEDS])
    n = sub.loc[(sub.seed==17)&(sub.policy=="gain_byte")].sort_values("batch").n.to_numpy()
    rng = np.random.default_rng(20261211)
    draws = rng.integers(len(n), size=(5000,len(n)))
    boot = 100 * d.mean(1)[draws].sum(1) / n[draws].sum(1)
    bounds = np.quantile(boot,[.025,.975])
    return dict(difference=float(100*d.mean(1).sum()/n.sum()), low=float(bounds[0]), high=float(bounds[1]),
                seeds=[float(x) for x in 100*d.sum(0)/n.sum()], batches=len(n))


def line_table(path, rows):
    path.write_text("\n".join(" & ".join(row)+r" \\" for row in rows)+"\n")


def make_figures(out, summaries, allm):
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"legend.fontsize":7,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    styles = {"random":("#51575f","o","--"),"entropy_byte":("#00765b","^",":"),
              "error_byte":("#2969a5","s","--"),"gain_byte":("#ac4324","D","-"),
              "oracle":("#816c90","x","-.")}
    fig, axes = plt.subplots(1,2,figsize=(6.9,2.6), sharex=True)
    for ax, (ds, title) in zip(axes, DATA.items()):
        m = allm[ds]
        for key,(color,mark,ls) in styles.items():
            vals = [100*m.loc[(m.policy==key)&(m.budget==b)].accuracy.mean() for b in BUDGETS]
            ax.plot([0]+BUDGETS, [summaries[ds]["preview"]]+vals, color=color, marker=mark,
                    linestyle=ls, markersize=3.6, lw=1.4, label=NAMES[key])
        ax.set(title=title, xticks=[0,10,25,50], xlabel="Fine-file byte allowance (%)")
        ax.grid(axis="y", alpha=.19)
    axes[0].set_ylabel("Final scene accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.5,1.02))
    fig.subplots_adjust(left=.085,right=.99,top=.76,bottom=.19,wspace=.22)
    fig.savefig(out / "budget-curves.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.35,2.25))
    keys = ["random","entropy_byte","error_byte","gain_byte"]
    names = ["Random","Entropy/B","Error/B","Gain/B"]
    y = np.arange(len(keys))
    for offset, (ds,hatch,color) in zip([-.16,.16],[("eurosat","","#2969a5"),("ucmerced","///","#b75b35")]):
        m = allm[ds]
        rr, hh = [], []
        for k in keys:
            s=m[(m.budget==25)&(m.policy==k)]
            rr.append(100*(s.repairs/s.n).mean())
            hh.append(-100*(s.harms/s.n).mean())
        ax.barh(y+offset, rr, .28, color=color, hatch=hatch, edgecolor=color, linewidth=.5, label=DATA[ds])
        ax.barh(y+offset, hh, .28, facecolor="white", edgecolor=color, hatch=hatch or "..", linewidth=.65)
    ax.axvline(0,color="#333333",lw=.7)
    ax.set(yticks=y, yticklabels=names, xlabel="Harms (left) and repairs (right) per 100 scenes")
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.48,1.01), frameon=False, borderaxespad=0)
    ax.grid(axis="x",alpha=.15)
    fig.tight_layout(pad=.45)
    fig.savefig(out / "repairs-harms.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def run(root):
    out = root / "report"
    out.mkdir(exist_ok=True)
    summaries, allm, avg, seeds, byclass = {}, {}, [], [], []
    for ds, title in DATA.items():
        base = root / ds
        m = pd.read_csv(base / "metrics.csv")
        allm[ds] = m
        b = pd.read_csv(base / "batches.csv.gz")
        info = json.loads((base / "data.json").read_text())
        manifest = pd.read_csv(base / "manifest.csv.gz")
        te = manifest[manifest.split=="test"]
        fixed = m[(m.policy=="gain_byte")&(m.budget==25)].sort_values("seed")
        cls = pd.read_csv(base / "classes.csv")
        scores = [pd.read_csv(base / f"seed{s}/test-scores.csv.gz") for s in SEEDS]
        transitions = []
        for sc in scores:
            pc,fc=sc.preview_pred==sc.label,sc.fine_pred==sc.label
            transitions.append([int((~pc&fc).sum()), int((pc&~fc).sum())])
        fits = [json.loads((base/f"seed{s}"/f"{v}-fit.json").read_text()) for s in SEEDS for v in ["preview","fine"]]
        summ = dict(preview=float(100*(fixed.preview_correct/fixed.n).mean()),
                    fine=float(100*(fixed.fine_correct/fixed.n).mean()), preview_seeds=(100*fixed.preview_correct/fixed.n).tolist(),
                    fine_seeds=(100*fixed.fine_correct/fixed.n).tolist(), intervals={k:interval(b,k) for k in BUDGETS},
                    test_n=len(te), cost_preview=float(te.preview_bytes.mean()+4), cost_fine=float(te.fine_bytes.mean()),
                    fine_quantiles=np.quantile(te.fine_bytes,[0,.1,.5,.9,1]).tolist(),
                    transitions=transitions, fit_seconds=float(sum(f["seconds"] for f in fits)),
                    parameters=fits[0]["parameters"], gain25={}, classes={})
        for k in NAMES:
            q = m[(m.policy==k)&(m.budget==25)]
            summ["gain25"][k]={f:float(q[f].mean()) for f in ["correct","repairs","harms","selected","used","cap","total_bytes","accuracy","utilization"]}
        for label, name in enumerate(info["labels"]):
            c=cls[cls.label==label]
            e=c[c.policy=="error_byte"].sort_values("seed")
            g=c[c.policy=="gain_byte"].sort_values("seed")
            summ["classes"][name]=dict(n=int(g.iloc[0].n), gain=float(100*(g.correct/g.n).mean()),
                                       delta=float(100*(g.correct.to_numpy()-e.correct.to_numpy()).mean()/g.n.iloc[0]),
                                       repaired=float(g.repairs.mean()),harmed=float(g.harms.mean()))
            byclass.append({"dataset":ds,"class":name,**summ["classes"][name]})
        summaries[ds]=summ
    for k, name in NAMES.items():
        ar=[name]
        for ds in DATA:
            for bud in BUDGETS:
                q=allm[ds].query("policy==@k and budget==@bud")
                ar.append(f"{100*q.accuracy.mean():.2f}")
        avg.append(ar)
        for bud in BUDGETS:
            sr=[name if bud==10 else "",str(bud)]
            for ds in DATA:
                q=allm[ds].query("policy==@k and budget==@bud").sort_values("seed")
                sr.extend(f"{100*x:.2f}" for x in q.accuracy)
            seeds.append(sr)
    line_table(out/"mean-rows.tex",avg)
    line_table(out/"seed-rows.tex",seeds)
    for ds in DATA:
        class_rows=[]
        for q in [r for r in byclass if r["dataset"]==ds]:
            name=q["class"]
            if ds=="ucmerced":
                name={"baseballdiamond":"baseball diamond","denseresidential":"dense residential",
                      "golfcourse":"golf course","mediumresidential":"medium residential",
                      "mobilehomepark":"mobile home park","parkinglot":"parking lot",
                      "sparseresidential":"sparse residential","storagetanks":"storage tanks",
                      "tenniscourt":"tennis court"}.get(name,name)
            else:
                name={"AnnualCrop":"Annual crop","HerbaceousVegetation":"Herb. vegetation",
                      "PermanentCrop":"Permanent crop","SeaLake":"Sea/lake"}.get(name,name)
            class_rows.append([name,str(q["n"]),f'{q["gain"]:.1f}',f'{q["delta"]:+.1f}',f'{q["repaired"]:.1f}',f'{q["harmed"]:.1f}'])
        line_table(out/f"{ds}-classes.tex",class_rows)
    pd.DataFrame(byclass).to_csv(out/"class-summary.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    make_figures(out,summaries,allm)
    for ds,s in summaries.items():
        print(ds, "primary",json.dumps(s["intervals"][25]),"preview/fine",s["preview"],s["fine"])


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    run(ap.parse_args().results)
