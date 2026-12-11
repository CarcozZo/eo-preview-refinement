"""Build paired decoded JPEG views and an image-level manifest from pinned archives."""
import argparse
import hashlib
import io
import json
import platform
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, features


ARCHIVES = {
    "eurosat": ("euro.zip", "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"),
    "ucmerced": ("ucmerced.zip", "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb"),
}


def digest(word):
    return hashlib.sha256(word.encode()).hexdigest()


def jpeg(im, side, quality):
    scaled = im.resize((side, side), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    scaled.save(encoded, format="JPEG", quality=quality, subsampling=2,
                optimize=False, progressive=False)
    size = encoded.tell()
    encoded.seek(0)
    with Image.open(encoded) as decoded:
        return np.array(decoded.convert("RGB")), size


def build(dataset, data, cache, results):
    fname, expected = ARCHIVES[dataset]
    archive = data / fname
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_hash != expected:
        raise ValueError(f"Archive checksum mismatch for {fname}")
    full_side = 64 if dataset == "eurosat" else 128
    source_splits, split_hashes = {}, {}
    if dataset == "eurosat":
        for split, source in [("train", "train"), ("cal", "val"), ("test", "test")]:
            path = data / f"spatial-{source}.txt"
            split_hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
            for line in path.read_text().splitlines():
                name = Path(line).name
                if name in source_splits:
                    raise ValueError("Overlapping published splits")
                source_splits[name] = split
    rows = []
    dropped = []
    previews, fine_views = [], []
    with zipfile.ZipFile(archive) as zf:
        by_class = defaultdict(list)
        for member in zf.namelist():
            rel = PurePosixPath(member)
            if (rel.suffix.lower() in {".jpg", ".tif", ".tiff"} and not
                    any(part.startswith((".", "__")) for part in rel.parts)):
                by_class[rel.parent.name].append(member)
        expected_classes = 10 if dataset == "eurosat" else 21
        assert len(by_class) == expected_classes, sorted(by_class)
        members = []
        for label, (cls, paths) in enumerate(sorted(by_class.items())):
            ordered = sorted(paths, key=lambda p: digest("uc-split-v1/" + PurePosixPath(p).name))
            for rank, member in enumerate(ordered):
                name = PurePosixPath(member).name
                split = (source_splits[name] if dataset == "eurosat" else
                         "train" if rank < 60 else "cal" if rank < 80 else "test")
                members.append((["train", "cal", "test"].index(split), cls + "/" + name, label, split, member))
        if dataset == "eurosat":
            assert len(members) == len(source_splits) == 27000
        else:
            assert len(members) == 2100
        seen = {}
        for _, ident, label, split, member in sorted(members):
            with Image.open(io.BytesIO(zf.read(member))) as src:
                im = src.convert("RGB")
            content = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            if content in seen:
                dropped.append({"removed": ident, "kept": seen[content], "split": split})
                continue
            seen[content] = ident
            preview, cp = jpeg(im, 16, 65)
            fine, cf = jpeg(im, full_side, 85)
            previews.append(preview)
            fine_views.append(fine)
            rows.append(dict(id=ident, label=label, split=split, pixel_sha256=content,
                             preview_bytes=cp, fine_bytes=cf))
    manifest = pd.DataFrame(rows)
    cache.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    np.save(cache / "preview.npy", np.stack(previews))
    np.save(cache / "fine.npy", np.stack(fine_views))
    manifest.to_csv(results / "manifest.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    info = dict(archive=fname, sha256=archive_hash, split_sha256=split_hashes,
                counts=dict(Counter(manifest.split)), duplicates=dropped,
                labels=sorted(by_class), fine_side=full_side, preview_side=16,
                pillow=Image.__version__, jpeg=features.version("jpg"), python=platform.python_version())
    (results / "data.json").write_text(json.dumps(info, indent=2) + "\n")
    print(dataset, info["counts"], "exact duplicates removed", len(dropped), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ARCHIVES)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    build(a.dataset, a.data, a.cache / a.dataset, a.results / a.dataset)
