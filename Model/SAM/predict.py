"""Run prompt-free GH-PGD semantic prediction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import morphology
import torch
from torch.utils.data import DataLoader, Dataset

from model import SAMSeg, sha


class ImageOnly(Dataset):
    def __init__(self, root, split):
        self.files = sorted((root / split / "image").glob("*.png"))
        if not self.files:
            raise ValueError("No inference RGB images")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as source:
            rgb = source.convert("RGB")
        if rgb.size != (512, 512):
            raise ValueError(f"Expected 512x512 RGB input: {path}")
        image = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255).permute(2, 0, 1).contiguous()
        return image, path.name


def common_postprocess(mask, min_size=30):
    mask = np.asarray(mask, dtype=bool)
    mask = ndimage.binary_fill_holes(mask)
    return morphology.remove_small_objects(mask, min_size=min_size).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("B", "L"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 42, 123), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    identity = f"SAM_Seg_{args.model}_R2"
    data = ImageOnly(args.data_root, args.split)
    if args.split == "test" and len(data) != 9433:
        raise ValueError("Expected exactly 9433 GH-PGD test images")
    if args.output.exists():
        raise FileExistsError(args.output)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (payload["config"]["experiment_name"], payload["seed"], payload["checkpoint_kind"]) != (
        identity, args.seed, "r2_validation_best_not_resume",
    ):
        raise ValueError("Expected corresponding SAM best checkpoint")
    model = SAMSeg(args.model)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=True, timeout=120 if args.workers else 0)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("raw_masks", "masks"):
        (args.output / name).mkdir()
    names = []
    with torch.inference_mode():
        for images, filenames in loader:
            prediction = model(images.to(device)).argmax(1).cpu().numpy().astype(np.uint8)
            for name, mask in zip(filenames, prediction):
                Image.fromarray(mask * 255).save(args.output / "raw_masks" / name)
                Image.fromarray(common_postprocess(mask) * 255).save(args.output / "masks" / name)
                names.append(name)
    manifest = dict(experiment_name=identity, seed=args.seed, split=args.split,
                    sample_count=len(names), checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=sha(args.checkpoint), postprocess="original_Common",
                    filename_sha256=hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest())
    (args.output / "prediction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
