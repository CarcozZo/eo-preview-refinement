"""Dedicated single-resolution control for the common scale selected at the 25% ceiling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import SEEDS
from train import train_one
from uniform import SIDES


def run(dataset, home):
    base = home / "results" / dataset
    cache = home / "cache" / dataset
    out = base / "fixed-scale"
    groups = pd.read_csv(base / "single-stream" / "batches.csv.gz").query("budget == 25")
    sides = groups.side.unique()
    if len(sides) != 1:
        raise ValueError("This diagnostic requires one feasible common side at the primary ceiling")
    side = int(sides[0])
    assert side == (48 if dataset=="eurosat" else 64)
    m = pd.read_csv(base/"manifest.csv.gz")
    views = np.load(cache/"uniform.npy", mmap_mode="c")
    k = SIDES[dataset].index(side)
    x = torch.as_tensor(views[k]).to("cuda").permute(0,3,1,2)
    y = torch.as_tensor(m.label.to_numpy(),device="cuda")
    fit = torch.as_tensor(np.flatnonzero(m.split=="train"),device="cuda")
    held_cpu = np.flatnonzero(m.split!="train")
    held = torch.as_tensor(held_cpu,device="cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    rows=[]
    for seed in SEEDS:
        train_one(dataset,cache,out,seed,"fine",x,y,fit,held,m.label.nunique(),24 if dataset=="eurosat" else 72)
        pred = np.load(out/f"seed{seed}/fine.npz")["prob"].argmax(1)
        is_test = m.iloc[held_cpu].split.to_numpy()=="test"
        correct = int((pred[is_test]==m.label.to_numpy()[held_cpu[is_test]]).sum())
        g=groups[groups.seed==seed]
        rows.append(dict(dataset=dataset,seed=seed,budget=25,side=side,n=int(is_test.sum()),
                         correct=correct,accuracy=correct/int(is_test.sum()),used=int(g.used.sum()),cap=int(g.cap.sum())))
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=SIDES)
    p.add_argument("--root",type=Path,default=Path("."))
    a=p.parse_args()
    run(a.dataset,a.root)
