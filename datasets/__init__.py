"""Split manifest loader for independently labelled test sets."""

import csv
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch


def read(path, n):
    path = Path(path)
    groups = {key: [] for key in ["train", "val", "test"]}
    seen = set()
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = (path.parent / r["path"]).resolve()
            if p in seen:
                raise ValueError("duplicate image path")
            seen.add(p)
            groups[r["split"]].append((p, int(r["label"])))
    if not groups["test"] or not groups["train"] or len(groups["val"]) != 1:
        raise ValueError("need training images, one validation image and test images")
    rows = sum(groups.values(), [])
    tx = transforms.Compose([transforms.Resize((n, n)), transforms.ToTensor()])
    x = []
    for p, _ in rows:
        with Image.open(p) as im:
            x.append(tx(im.convert("RGB")))
    return torch.stack(x), torch.tensor([r[1] for r in rows]), len(groups["train"])
