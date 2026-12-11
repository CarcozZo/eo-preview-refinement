"""Post-primary single-stream control under the same total JPEG-byte ceilings."""
import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

from prepare import ARCHIVES, jpeg
from train import network
from evaluate import GZIP, SEEDS, BUDGETS


SIDES = {"eurosat":[16,24,32,40,48,64], "ucmerced":[16,32,48,64,80,96,128]}


def make_views(dataset, home):
    out = home / "results" / dataset / "single-stream"
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(home / "results" / dataset / "manifest.csv.gz")
    cache = home / "cache" / dataset
    fname, expected = ARCHIVES[dataset]
    archive = home / "data" / fname
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    sides = SIDES[dataset]
    inp = 48 if dataset=="eurosat" else 64
    views = np.lib.format.open_memmap(cache/"uniform.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(sides),len(m),inp,inp,3))
    costs = np.zeros((len(m),len(sides)), dtype=int)
    with zipfile.ZipFile(archive) as z:
        lookup = {"/".join(PurePosixPath(f).parts[-2:]): f for f in z.namelist()
                  if not any(p.startswith((".","__")) for p in PurePosixPath(f).parts)}
        for i, ident in enumerate(m.id):
            with Image.open(io.BytesIO(z.read(lookup[ident]))) as img:
                im = img.convert("RGB")
            for k, side in enumerate(sides):
                q = 65 if k==0 else 85 if k==len(sides)-1 else 75
                rgb, costs[i,k] = jpeg(im,side,q)
                views[k,i] = Image.fromarray(rgb).resize((inp,inp), Image.Resampling.BILINEAR)
    assert np.array_equal(costs[:,0],m.preview_bytes) and np.array_equal(costs[:,-1],m.fine_bytes)
    views.flush()
    csv = pd.DataFrame(costs, columns=[str(s) for s in sides])
    csv.insert(0,"id",m.id)
    csv.to_csv(out/"costs.csv.gz", index=False, compression=GZIP)


def experiment(dataset, home):
    base = home / "results" / dataset
    out = base / "single-stream"
    m = pd.read_csv(base/"manifest.csv.gz")
    sides = SIDES[dataset]
    shape_views = np.load(home/"cache"/dataset/"uniform.npy",mmap_mode="c")
    data = torch.as_tensor(shape_views).to("cuda").permute(0,1,4,2,3)
    labels = torch.as_tensor(m.label.to_numpy(),device="cuda")
    fit = torch.as_tensor(np.flatnonzero(m.split=="train"),device="cuda")
    table = pd.read_csv(base/"seed17"/"test-scores.csv.gz")[["id","batch","label","preview_bytes","fine_bytes"]]
    ids = torch.as_tensor(pd.Series(np.arange(len(m)), index=m.id).loc[table.id].to_numpy(), device="cuda")
    sizes = pd.read_csv(out/"costs.csv.gz").set_index("id").loc[table.id,[str(s) for s in sides]].to_numpy()
    epochs = 24 if dataset=="eurosat" else 72
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    batch_rows = []
    for seed in SEEDS:
        start = time.monotonic()
        torch.manual_seed(seed+2039)
        rng = np.random.default_rng(seed+2039)
        net = network(m.label.nunique(),"fine").to("cuda", memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0005)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00004)
        for epoch in range(epochs):
            net.train()
            order = fit[torch.randperm(len(fit),device="cuda")]
            for ix in order.split(128):
                k = int(rng.integers(len(sides)))
                x = data[k,ix].float().div_(127.5).sub_(1)
                x = torch.rot90(x,int(rng.integers(4)),(2,3))
                if rng.integers(2):
                    x = torch.flip(x,(3,))
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = nn.functional.cross_entropy(net(x.contiguous(memory_format=torch.channels_last)),labels[ix])
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        pred = np.empty((len(ids),len(sides)),dtype=int)
        with torch.inference_mode():
            for k in range(len(sides)):
                chunks = []
                for ix in ids.split(128):
                    x = data[k,ix].float().div_(127.5).sub_(1)
                    chunks.append(net(x.contiguous(memory_format=torch.channels_last)).argmax(1).cpu().numpy())
                pred[:,k] = np.concatenate(chunks)
        predictions = pd.DataFrame(pred,columns=[str(s) for s in sides])
        predictions.insert(0,"id",table.id)
        predictions.to_csv(out/f"seed{seed}-predictions.csv.gz",index=False,compression=GZIP)
        for batch,g in table.groupby("batch"):
            ix = g.index.to_numpy()
            costs = sizes[ix].sum(0)
            for b in BUDGETS:
                cap = int((g.preview_bytes+4).sum()) + int(g.fine_bytes.sum())*b//100
                ok = np.flatnonzero(costs<=cap)
                assert len(ok)>0
                k = int(ok[-1])
                batch_rows.append(dict(dataset=dataset,seed=seed,batch=batch,budget=b,n=len(g),
                                       side=sides[k],cap=cap,used=int(costs[k]),
                                       correct=int((pred[ix,k]==g.label.to_numpy()).sum())))
        receipt=dict(seed=seed,actual_seed=seed+2039,epochs=epochs,seconds=round(time.monotonic()-start,3),
                     file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     device=torch.cuda.get_device_name(),torch=torch.__version__,python=platform.python_version())
        (out/f"seed{seed}-fit.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(dataset,seed,"uniform complete",receipt["seconds"],flush=True)
    frame = pd.DataFrame(batch_rows)
    frame.to_csv(out/"batches.csv.gz",index=False,compression=GZIP)
    total = frame.groupby(["dataset","seed","budget"],as_index=False)[["n","cap","used","correct"]].sum()
    total["accuracy"] = total.correct/total.n
    total.to_csv(out/"metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=SIDES)
    p.add_argument("--root",type=Path,default=Path("."))
    a=p.parse_args()
    make_views(a.dataset,a.root)
    experiment(a.dataset,a.root)
