"""Binary greenhouse dataset for the independent unified SAM experiments."""
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


IMAGE_DIR_NAMES = ("image", "images")
MASK_DIR_NAMES = ("mask", "masks")
VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _find_child(root: Path, names):
    for name in names:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Expected one of {names} under {root}")


class GreenhouseDataset(Dataset):
    def __init__(self, data_root, split, image_size=512, augment=False):
        split_root = Path(data_root) / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Split does not exist: {split_root}")
        self.image_dir = _find_child(split_root, IMAGE_DIR_NAMES)
        self.mask_dir = _find_child(split_root, MASK_DIR_NAMES)
        self.image_size = int(image_size)
        self.augment = bool(augment)

        masks = {path.stem: path for path in self.mask_dir.iterdir()
                 if path.is_file() and path.suffix.lower() in VALID_SUFFIXES}
        images = {path.stem: path for path in self.image_dir.iterdir()
                  if path.is_file() and path.suffix.lower() in VALID_SUFFIXES}
        missing_images = sorted(set(masks) - set(images))
        missing_masks = sorted(set(images) - set(masks))
        if missing_images or missing_masks:
            raise RuntimeError(
                f"Image/mask filenames are not paired in {split_root}; "
                f"missing images={missing_images[:3]}, missing masks={missing_masks[:3]}"
            )
        self.samples = [(stem, images[stem], masks[stem]) for stem in sorted(images)]
        if not self.samples:
            raise RuntimeError(f"No paired image/mask files found in {split_root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        stem, image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = source.convert("L")
        if image.size != (self.image_size, self.image_size) or mask.size != (self.image_size, self.image_size):
            raise ValueError(
                f"{stem} is not {self.image_size}x{self.image_size}. "
                "Use the same pre-tiled 512x512 dataset as the other models."
            )
        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.int64)
        if self.augment:
            if random.random() < 0.5:
                image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
            if random.random() < 0.5:
                image, mask = image[::-1, :].copy(), mask[::-1, :].copy()
            turns = random.randrange(4)
            if turns:
                image, mask = np.rot90(image, turns).copy(), np.rot90(mask, turns).copy()
        return {
            "image": torch.from_numpy(image).permute(2, 0, 1).contiguous(),
            "mask": torch.from_numpy(mask).long(),
            "id": stem,
        }


import argparse
import json
import os

from torch.nn import functional as F
from torch.utils.data import DataLoader

from evaluate import MetricsCalculator
from model import SAMSeg, sha

SEEDS = (0, 42, 123)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)

def atomic_save(path, value, tensor=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if tensor:
        torch.save(value, temporary)
    else:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def validate(model, loader, device):
    model.eval()
    meter = MetricsCalculator(2)
    loss_sum, pixels = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device))
            target = batch["mask"].to(device)
            loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
            pixels += target.numel()
            meter.update(logits.argmax(1), batch["mask"])
    return loss_sum / pixels, meter.get_metrics(["其他", "塑料大棚"])


def train(args):
    train_data = GreenhouseDataset(args.data_root, "train", augment=True)
    val_data = GreenhouseDataset(args.data_root, "val", augment=False)
    seed_all(args.seed)
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=args.workers, pin_memory=True, drop_last=False,
        timeout=120 if args.workers else 0, persistent_workers=bool(args.workers),
    )
    val_loader = DataLoader(val_data, batch_size=args.batch_size, pin_memory=True)
    output = args.output_root / f"SAM-{args.model}" / f"Seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir()
    config = dict(vars(args), variant=args.model, experiment_name=f"SAM_Seg_{args.model}_R2",
                  learning_rate=1e-4, weight_decay=1e-4, optimizer="AdamW",
                  scheduler="ReduceLROnPlateau", loss="cross_entropy", amp=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    atomic_save(output / "effective_config.json", config)
    model = SAMSeg(args.model, args.pretrained).to(device)
    atomic_save(output / "pretraining_load_report.json", model.pretraining_report)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4,
        weight_decay=1e-4, betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5,
    )
    history, best, updates = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(image), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
            running += loss.item() * image.shape[0]

        val_loss, metrics = validate(model, val_loader, device)
        scheduler.step(val_loss)
        improved = metrics["mean_iou"] > best
        if improved:
            best = metrics["mean_iou"]
        row = dict(epoch=epoch, train_loss=running / len(train_data),
                   val_loss=val_loss, lr=optimizer.param_groups[0]["lr"], **metrics)
        history.append(row)
        payload = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                       scheduler_state_dict=scheduler.state_dict(), epoch=epoch, seed=args.seed,
                       best_val_miou=best, config=config, pretraining_report=model.pretraining_report,
                       checkpoint_kind="r2_epoch_snapshot_not_exact_resume",
                       resume_supported=False, optimizer_updates=updates)
        atomic_save(checkpoint_dir / "last_model.pth", payload, tensor=True)
        if improved:
            payload["checkpoint_kind"] = "r2_validation_best_not_resume"
            atomic_save(checkpoint_dir / "best_model.pth", payload, tensor=True)
        atomic_save(output / "training_history.json", history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    atomic_save(output / "completed.json", dict(seed=args.seed, epochs=args.epochs,
                best_validation_miou=best, best_sha256=sha(checkpoint_dir / "best_model.pth"),
                optimizer_updates=updates))


def main():
    parser = argparse.ArgumentParser(description="Train a SAM semantic baseline.")
    parser.add_argument("--model", choices=("B", "L"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive and workers nonnegative")
    if not torch.cuda.is_available():
        parser.error("training requires CUDA")
    train(args)


if __name__ == "__main__":
    main()
