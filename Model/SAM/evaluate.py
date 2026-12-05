"""Single source of truth for pixel-, boundary- and object-level evaluation."""
from pathlib import Path

import numpy as np
import torch


STRUCT_8 = np.ones((3, 3), dtype=np.uint8)


class MetricsCalculator:
    """Streaming pixel-level semantic-segmentation metrics for training/validation."""
    def __init__(self, num_classes=2):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.confusion_matrix_storage = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds, targets):
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
        if preds.ndim == 4:
            preds = np.argmax(preds, axis=1)
        preds, targets = np.asarray(preds, dtype=np.int64).ravel(), np.asarray(targets, dtype=np.int64).ravel()
        self.confusion_matrix_storage += np.bincount(
            self.num_classes * targets + preds, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

    def get_metrics(self, class_names=None):
        cm = self.confusion_matrix_storage.astype(np.float64)
        tp = np.diag(cm)
        precision = tp / (cm.sum(0) + 1e-10)
        recall = tp / (cm.sum(1) + 1e-10)
        iou = tp / (cm.sum(0) + cm.sum(1) - tp + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)
        result = {'overall_accuracy': float(tp.sum() / (cm.sum() + 1e-10)),
                  'mean_iou': float(iou.mean()), 'mean_precision': float(precision.mean()),
                  'mean_recall': float(recall.mean()), 'mean_f1': float(f1.mean()),
                  'foreground_iou': float(iou[1]), 'foreground_precision': float(precision[1]),
                  'foreground_recall': float(recall[1]), 'foreground_f1': float(f1[1])}
        for i in range(self.num_classes):
            name = class_names[i] if class_names and i < len(class_names) else f'class_{i}'
            result.update({f'{name}_iou': float(iou[i]), f'{name}_precision': float(precision[i]),
                           f'{name}_recall': float(recall[i]), f'{name}_f1': float(f1[i])})
        return result

    def print_metrics(self, class_names=None):
        for key, value in self.get_metrics(class_names).items():
            print(f'{key}: {value:.4f}')


class UnifiedEvaluator:
    """Pixel metrics plus Boundary IoU, HD95, ASD, ASSD and GOC/GUC/GTC."""
    def __init__(self, boundary_ratio=0.02):
        self.pixel = MetricsCalculator(2)
        self.boundary_ratio = boundary_ratio
        self.values = {key: [] for key in ('Boundary_IoU', 'HD95', 'ASD', 'ASSD', 'MED2', 'Object_F1', 'Counting_MAE', 'Counting_RMSE')}
        self.goc_num = self.guc_num = self.gtc_num = self.g_den = 0.0

    @staticmethod
    def _components(mask):
        from scipy.ndimage import label
        return label(mask.astype(np.uint8), structure=STRUCT_8)

    def _boundary_band(self, mask):
        import cv2
        h, w = mask.shape
        width = max(1, int(round(self.boundary_ratio * np.hypot(h, w))))
        return (mask - cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=width) > 0).astype(np.uint8)

    @staticmethod
    def _thin_boundary(mask):
        import cv2
        kernel = np.ones((3, 3), np.uint8)
        return (cv2.dilate(mask, kernel) - cv2.erode(mask, kernel) > 0).astype(np.uint8)

    def _surface_metrics(self, gt, pred):
        from scipy.spatial import cKDTree
        gt_points, pred_points = np.argwhere(self._thin_boundary(gt)), np.argwhere(self._thin_boundary(pred))
        if not len(gt_points) and not len(pred_points): return 0.0, 0.0, 0.0
        if not len(gt_points) or not len(pred_points): return np.nan, np.nan, np.nan
        d_pred, _ = cKDTree(gt_points).query(pred_points)
        d_gt, _ = cKDTree(pred_points).query(gt_points)
        return (float(max(np.percentile(d_pred, 95), np.percentile(d_gt, 95))), float(d_gt.mean()),
                float((d_gt.mean() + d_pred.mean()) / 2))

    def _med2(self, gt, pred):
        """Modified Euclidean Distance 2 (Novelli et al., 2016)."""
        gt_labels, m = self._components(gt)
        pred_labels, _ = self._components(pred)
        if m == 0:
            return 0.0 if not pred.any() else np.nan

        gt_area = np.bincount(gt_labels.ravel())
        pred_area = np.bincount(pred_labels.ravel())
        overlap = np.bincount(
            gt_labels.ravel() * len(pred_area) + pred_labels.ravel(),
            minlength=len(gt_area) * len(pred_area),
        ).reshape(len(gt_area), len(pred_area))[1:, 1:]

        corresponding = (overlap > gt_area[1:, None] / 2) | (overlap > pred_area[None, 1:] / 2)
        included = corresponding.any(axis=1)
        if not included.any():
            return np.nan

        n = int(m - included.sum())
        v = int(corresponding.any(axis=0).sum())
        counts = corresponding.sum(axis=1)
        vmax = int(counts.max())
        outside_areas = pred_area[None, 1:] - overlap
        matched_outside = outside_areas[corresponding]
        max_outside = float(matched_outside.max())

        pse_new = float(matched_outside.sum() + n * max_outside) / float(gt_area[1:][included].sum())
        nsr_new = abs(m - v - n * vmax) / float(m - n)
        return float(np.hypot(pse_new, nsr_new))

    def _object_f1_and_counting(self, gt, pred):
        from scipy.optimize import linear_sum_assignment
        gt_labels, n_gt = self._components(gt); pred_labels, n_pred = self._components(pred)
        if n_gt == 0 and n_pred == 0: object_f1 = 1.0
        elif n_gt == 0 or n_pred == 0: object_f1 = 0.0
        else:
            iou = np.zeros((n_gt, n_pred), dtype=np.float64)
            for i in range(1, n_gt + 1):
                gt_part = gt_labels == i
                for j in np.unique(pred_labels[gt_part]):
                    if j:
                        pred_part = pred_labels == j
                        iou[i - 1, j - 1] = np.logical_and(gt_part, pred_part).sum() / (np.logical_or(gt_part, pred_part).sum() + 1e-10)
            rows, cols = linear_sum_assignment(1 - iou)
            true_positive = sum(iou[i, j] >= 0.5 for i, j in zip(rows, cols))
            object_f1 = 2 * true_positive / (n_gt + n_pred + 1e-10)
        count_error = n_pred - n_gt
        return object_f1, abs(count_error), count_error ** 2

    def _object_errors(self, gt, pred):
        gt_labels, _ = self._components(gt)
        pred_labels, count = self._components(pred)
        for index in range(1, count + 1):
            component = pred_labels == index
            area = float(component.sum())
            matched = np.unique(gt_labels[component]); matched = matched[matched > 0]
            if len(matched):
                overlaps = [(np.logical_and(gt_labels == value, component).sum(), value) for value in matched]
                overlap, value = max(overlaps)
                reference_area = float((gt_labels == value).sum())
                over, under = 1 - overlap / (reference_area + 1e-10), 1 - overlap / (area + 1e-10)
            else:
                over = under = 1.0
            total = np.sqrt((over ** 2 + under ** 2) / 2)
            self.goc_num += over * area; self.guc_num += under * area; self.gtc_num += total * area; self.g_den += area

    def update(self, pred, gt):
        pred, gt = (np.asarray(pred) > 0).astype(np.uint8), (np.asarray(gt) > 0).astype(np.uint8)
        if pred.shape != gt.shape: raise ValueError(f'Prediction/GT shape mismatch: {pred.shape} vs {gt.shape}')
        self.pixel.update(pred, gt)
        if not pred.sum() and not gt.sum(): boundary_iou = 1.0
        elif not pred.sum() or not gt.sum(): boundary_iou = 0.0
        else:
            p_band, g_band = self._boundary_band(pred), self._boundary_band(gt)
            boundary_iou = np.logical_and(p_band, g_band).sum() / (np.logical_or(p_band, g_band).sum() + 1e-10)
        self.values['Boundary_IoU'].append(boundary_iou)
        hd95, asd, assd = self._surface_metrics(gt, pred)
        med2 = self._med2(gt, pred)
        self.values['HD95'].append(hd95); self.values['ASD'].append(asd); self.values['ASSD'].append(assd); self.values['MED2'].append(med2)
        object_f1, count_mae, count_mse = self._object_f1_and_counting(gt, pred)
        self.values['Object_F1'].append(object_f1); self.values['Counting_MAE'].append(count_mae); self.values['Counting_RMSE'].append(count_mse)
        self._object_errors(gt, pred)

    def results(self):
        result = self.pixel.get_metrics(class_names=['其他', '塑料大棚'])
        result.update({key: float(np.nanmean(values)) if values else 0.0 for key, values in self.values.items() if key != 'Counting_RMSE'})
        result['Counting_RMSE'] = float(np.sqrt(np.nanmean(self.values['Counting_RMSE']))) if self.values['Counting_RMSE'] else 0.0
        result.update({'GOC': self.goc_num / (self.g_den + 1e-10), 'GUC': self.guc_num / (self.g_den + 1e-10),
                       'GTC': self.gtc_num / (self.g_den + 1e-10)})
        return result



import argparse
import csv
import hashlib
import json
from PIL import Image

SEEDS = (0, 42, 123)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_seed(root, identity, seed, split, truth):
    manifest = json.loads((root / "prediction_manifest.json").read_text(encoding="utf-8-sig"))
    names = sorted(p.name for p in truth.glob("*.png"))
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if (manifest["experiment_name"], manifest["seed"], manifest["split"]) != (identity, seed, split):
        raise ValueError(f"Prediction manifest identity mismatch: {root}")
    if not names or manifest["sample_count"] != len(names) or manifest["filename_sha256"] != digest:
        raise ValueError(f"Manifest/GT file list mismatch: {root}")

    rows = []
    for variant, subdir in (("raw", "raw_masks"), ("common", "masks")):
        masks = root / subdir
        if {p.name for p in masks.glob("*.png")} != set(names):
            raise ValueError(f"Prediction/GT pairing mismatch: {masks}")
        evaluator = UnifiedEvaluator()
        for name in names:
            with Image.open(masks / name) as source:
                pred = np.asarray(source.convert("L")) > 0
            with Image.open(truth / name) as source:
                gt = np.asarray(source.convert("L")) > 0
            evaluator.update(pred, gt)
        rows.append(dict(model=identity, seed=seed, prediction_variant=variant, **evaluator.results()))
    return rows


def summarize(rows):
    output = []
    for variant in ("raw", "common"):
        group = [row for row in rows if row["prediction_variant"] == variant]
        summary = dict(model=group[0]["model"], prediction_variant=variant)
        for key in group[0]:
            if key in ("model", "seed", "prediction_variant"):
                continue
            values = np.array([row[key] for row in group], dtype=float)
            # Match the existing pandas groupby mean/std skip-NaN convention.
            summary[key + "_mean"] = float(np.nanmean(values))
            summary[key + "_std"] = float(np.nanstd(values, ddof=1))
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser(description="Evaluate raw and Common SAM predictions.")
    parser.add_argument("--model", choices=("B", "L"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True,
                        help="Directory containing Seed_0, Seed_42 and Seed_123")
    parser.add_argument("--prediction-subdir", default="predict")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Evaluate one seed instead of all three")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    identity = f"SAM_Seg_{args.model}_R2"
    truth = args.data_root / args.split / "mask"
    seeds = SEEDS if args.seed is None else (args.seed,)
    rows = [
        row for seed in seeds
        for row in evaluate_seed(args.prediction_root / f"Seed_{seed}" / args.prediction_subdir,
                                 identity, seed, args.split, truth)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "per_seed.csv", rows)
    if args.seed is None:
        write_csv(args.output / "mean_std.csv", summarize(rows))


if __name__ == "__main__":
    main()
