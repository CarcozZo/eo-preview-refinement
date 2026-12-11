#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
euro=https://huggingface.co/datasets/torchgeo/eurosat/resolve/68508cef507a0dca26a913adda91d5fc60b28d89
uc=https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a
curl -fL --retry 3 "$euro/EuroSAT.zip?download=true" -o data/euro.zip
curl -fL --retry 3 "$uc/UCMerced_LandUse.zip?download=true" -o data/ucmerced.zip
for part in train val test; do
  curl -fL --retry 3 "$euro/eurosat-spatial-$part.txt" -o "data/spatial-$part.txt"
done
