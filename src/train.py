"""Fit final-epoch classifiers and export held-out probabilities. Run once per dataset."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.path = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                  nn.BatchNorm2d(cout), nn.ReLU(),
                                  nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(cout))
        self.skip = (nn.Identity() if cin == cout and stride == 1 else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        return torch.relu(self.path(x) + self.skip(x))


def network(nclasses, view):
    return nn.Sequential(nn.Conv2d(3, 32, 3, 1 if view == "preview" else 2, 1, bias=False),
                         nn.BatchNorm2d(32), nn.ReLU(), Block(32, 32, 1), Block(32, 48, 2),
                         Block(48, 80, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(80, nclasses))


def train_one(dataset, cache, results, seed, view, x_u8, labels, fit, held, nclasses, epochs):
    start = time.monotonic()
    runseed = seed + (1009 if view == "fine" else 0)
    torch.manual_seed(runseed)
    rng = np.random.default_rng(runseed)
    net = network(nclasses, view).to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00004)
    trace = []
    for epoch in range(epochs):
        net.train()
        order = fit[torch.randperm(len(fit), device="cuda")]
        losses = torch.zeros((), device="cuda")
        for ids in order.split(128):
            x = x_u8[ids].float().div_(127.5).sub_(1)
            x = torch.rot90(x, int(rng.integers(4)), (2, 3))
            if rng.integers(2):
                x = torch.flip(x, (3,))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(net(x.contiguous(memory_format=torch.channels_last)), labels[ids])
            loss.backward()
            opt.step()
            losses += loss.detach() * len(ids)
        sched.step()
        trace.append(float(losses / len(fit)))
        if (epoch + 1) % 12 == 0:
            print(dataset, seed, view, epoch + 1, f"training CE {trace[-1]:.3f}", flush=True)
    net.eval()
    output = []
    with torch.inference_mode():
        for ids in held.split(128):
            x = x_u8[ids].float().div_(127.5).sub_(1)
            output.append(net(x.contiguous(memory_format=torch.channels_last)).softmax(1).cpu().numpy())
    run = results / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run / f"{view}.npz", row=held.cpu().numpy(), prob=np.concatenate(output))
    receipt = dict(dataset=dataset, view=view, seed=seed, actual_seed=runseed, epochs=epochs,
                   train_rows=len(fit), held_rows=len(held), parameters=sum(p.numel() for p in net.parameters()),
                   seconds=round(time.monotonic()-start, 3), loss=trace, device=torch.cuda.get_device_name(),
                   torch=torch.__version__, cudnn=torch.backends.cudnn.version(), cuda=torch.version.cuda,
                   numpy=np.__version__, python=platform.python_version(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (run / f"{view}-fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(dataset, seed, view, "completed", receipt["seconds"], flush=True)


def run(a):
    cache, results = a.cache / a.dataset, a.results / a.dataset
    rows = pd.read_csv(results / "manifest.csv.gz")
    labels = torch.tensor(rows.label.to_numpy(), dtype=torch.long, device="cuda")
    fit = torch.as_tensor(np.flatnonzero(rows.split == "train"), device="cuda")
    held = torch.as_tensor(np.flatnonzero(rows.split != "train"), device="cuda")
    epochs = {"eurosat": 24, "ucmerced": 72}[a.dataset]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for view in ("preview", "fine"):
        x = torch.from_numpy(np.load(cache / f"{view}.npy")).to("cuda").permute(0, 3, 1, 2)
        for seed in a.seeds:
            train_one(a.dataset, cache, results, seed, view, x, labels, fit, held, rows.label.nunique(), epochs)
        del x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["eurosat", "ucmerced"])
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 31, 53])
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    run(p.parse_args())
