"""Check specialist and recognition results and write the publication-facing numeric record."""
import argparse
import hashlib
import importlib.metadata as pkg
import json
from pathlib import Path

import numpy as np
import pandas as pd


def table(path,rows):
    path.write_text("\n".join(" & ".join(r)+r" \\" for r in rows)+"\n")


def run(root, verification_only=False):
    out=root/"report"
    summary=json.loads((out/"summary.json").read_text())
    uniform=json.loads((out/"uniform-summary.json").read_text())
    display, fix_rows, ledger, allmetrics = {}, [], [], {}
    names={"random":"Random","smallest":"Smallest file","uncertainty":"MSP uncertainty",
           "entropy_byte":"Entropy/byte","error_byte":"Error/byte","gain":"Gain","gain_byte":"Gain/byte","oracle":"Hindsight bound"}
    hours=0.
    for ds in ["eurosat","ucmerced"]:
        base=root/ds
        m=pd.read_csv(base/"manifest.csv.gz")
        q=pd.read_csv(base/"metrics.csv")
        allmetrics[ds]=q
        held=np.flatnonzero(m.split!="train")
        te=m.iloc[held].split.to_numpy()=="test"
        y=m.label.to_numpy()[held[te]]
        single=pd.read_csv(base/"single-stream"/"metrics.csv").query("budget==25").sort_values("seed")
        fixed=pd.read_csv(base/"fixed-scale"/"metrics.csv").sort_values("seed")
        s=summary[ds]
        assert fixed.seed.tolist()==[17,31,53]
        for r in fixed.itertuples():
            raw=np.load(base/"fixed-scale"/f"seed{r.seed}"/"fine.npz")
            assert np.array_equal(raw["row"],held)
            assert int((raw["prob"][te].argmax(1)==y).sum())==r.correct and len(y)==r.n
            old=single[single.seed==r.seed].iloc[0]
            assert r.used==old.used and r.cap==old.cap
        label="EuroSAT" if ds=="eurosat" else "UC Merced"
        f_acc=float(100*(fixed.correct/fixed.n).mean())
        fix_rows.append([label,str(int(fixed.side.iloc[0]))]+[f"{100*k:.2f}" for k in fixed.accuracy]+[f"{f_acc:.2f}"])
        primary=q.query("budget==25 and policy=='gain_byte'").sort_values("seed")
        comparator=q.query("budget==25 and policy=='error_byte'").sort_values("seed")
        stamp=s["intervals"]["25"]
        assert np.isclose(100*(primary.accuracy.to_numpy()-comparator.accuracy.to_numpy()).mean(),stamp["difference"])
        display[ds]={"preview_pct":round(s["preview"],2),"all_fine_pct":round(s["fine"],2),
                     "gain_pct":round(100*primary.accuracy.mean(),2),"error_pct":round(100*comparator.accuracy.mean(),2),
                     "delta_pp":round(stamp["difference"],2),"ci_low":round(stamp["low"],2),"ci_high":round(stamp["high"],2),
                     "gain_correct_by_seed":(primary.correct.to_numpy()-comparator.correct.to_numpy()).tolist(),
                     "single_multiscale_pct":round(uniform[ds]["25"]["single_accuracy"],2),"single_fixed_pct":round(f_acc,2),
                     "test_scenes":len(y)}
        hours += s["fit_seconds"]
        for seed in [17,31,53]:
            for path in [base/"fixed-scale"/f"seed{seed}"/"fine-fit.json",base/"single-stream"/f"seed{seed}-fit.json"]:
                hours+=json.loads(path.read_text())["seconds"]
    if verification_only:
        print("PASS: six dedicated classifiers, held-out probabilities, correct counts and identical single-stream costs")
        return
    for k,title in names.items():
        for b in [10,25,50]:
            row=[title if b==10 else "",str(b)]
            for ds,q in allmetrics.items():
                a=q[(q.policy==k)&(q.budget==b)]
                row.extend([f"{a.selected.mean():,.1f}",f"{a.repairs.mean():.1f}",f"{a.harms.mean():.1f}",
                            f"{(a.total_bytes/a.n).mean():,.1f}",f"{100*a.utilization.mean():.1f}"])
            ledger.append(row)
    table(out/"fixed-rows.tex",fix_rows)
    table(out/"traffic-rows.tex",ledger)
    (out/"paper-numbers.json").write_text(json.dumps(display,indent=2)+"\n")
    claims=[{"id":ds+"-"+k,"source":"results/report/paper-numbers.json","value":v}
            for ds,record in display.items() for k,v in record.items() if not isinstance(v,list)]
    (out/"aris-claims.json").write_text(json.dumps(claims,indent=2)+"\n")
    versions={k:pkg.version(k) for k in ["numpy","pandas","Pillow","matplotlib","scipy","scikit-learn","torch"]}
    checks=dict(versions=versions,model_fit_count=24,total_recorded_fit_seconds=round(hours,3),
                heldout_images=sum(s["test_scenes"] for s in display.values()),primary_routing_cells=144,
                additional_control_cells=24,technical_checks="primary replay and single-stream replay required separately",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"environment.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(display,indent=2))
    print("Fit seconds across all models:",round(hours,3))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--verify-only", action="store_true", help="Check the six dedicated-scale results using only NumPy and pandas")
    args=p.parse_args()
    run(args.results,args.verify_only)
