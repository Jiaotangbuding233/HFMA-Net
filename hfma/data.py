"""RGB images and paired crops for RESIDE-style datasets."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def image_files(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.iterdir())
    images = [
        p
        for p in files
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ]
    if not images:
        raise ValueError(f"No supported images in {path}")
    return images


def read_image(path, device="cpu"):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    return torch.from_numpy(rgb).to(device).permute(2, 0, 1).float().div_(255)


def save_image(x, path):
    rgb = (x.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(rgb).save(path)


def pair_images(hazy, clear):
    targets = {}
    for path in image_files(clear):
        if path.stem in targets:
            raise ValueError(f"Ambiguous clear image stem {path.stem}")
        targets[path.stem] = path
    pairs = []
    for path in image_files(hazy):
        key = path.stem if path.stem in targets else path.stem.split("_", 1)[0]
        if key not in targets:
            raise FileNotFoundError(f"No clear image for {path.name} in {clear}")
        pairs.append((path, targets[key]))
    return pairs


class PairedImages(Dataset):
    def __init__(self, root, crop_size=None, flips=False):
        root = Path(root)
        self.pairs = pair_images(root / "hazy", root / "clear")
        self.crop_size = crop_size
        self.flips = flips

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        hazy, clear = self.pairs[index]
        x, y = read_image(hazy), read_image(clear)
        if x.shape != y.shape:
            raise ValueError(f"Unaligned image pair {hazy.name}, {clear.name}")
        size = self.crop_size
        if size is None:
            return x, y
        h, w = x.shape[-2:]
        if min(h, w) < size:
            raise ValueError(
                f"{hazy.name} is smaller than the requested {size}-pixel crop"
            )
        top = random.randint(0, h - size)
        left = random.randint(0, w - size)
        pair = torch.stack(
            [im[:, top : top + size, left : left + size] for im in (x, y)]
        )
        pair = pair.rot90(random.randrange(4), (-2, -1))
        if self.flips:
            for axis in (-1, -2):
                if random.random() < 0.5:
                    pair = pair.flip(axis)
        return pair[0], pair[1]
