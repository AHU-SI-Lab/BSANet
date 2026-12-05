# SAM segmentation baselines for GH-PGD

SAM-Seg-B and SAM-Seg-L adapt SAM ViT-B and ViT-L to binary, prompt-free greenhouse segmentation on 512 × 512 RGB tiles. They share the same code. The image and prompt encoders are frozen and kept in evaluation mode. The original no-mask embedding is used with empty point, box and mask inputs. The mask decoder has two semantic mask tokens for background and greenhouses. No multiscale adapter is enabled.

## Environment

The experiment environment used Python 3.9.18 and PyTorch 2.7.1 with CUDA 12.8. Training requires CUDA. Prediction can use CPU or CUDA. Install the appropriate PyTorch build for your environment. The following commands reproduce the Windows CUDA software versions used for this export.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 Pillow==10.0.1 scipy==1.13.1 scikit-image==0.22.0 opencv-python==4.9.0.80
```

Download the official ViT-B and ViT-L checkpoints from the [SAM model checkpoints section](https://github.com/facebookresearch/segment-anything#model-checkpoints). Keep the filenames `sam_vit_b_01ec64.pth` and `sam_vit_l_0b3195.pth`. The loader verifies SHA-256 and adapts the absolute and global relative position tables to the 512-pixel grid. It strictly loads reused tensors and retains the original initialization for the three incompatible two-class decoder tensors.

## Data layout

```text
data/
  train/image/   train/mask/
  val/image/     val/mask/
  test/image/    test/mask/
```

Provide paired 512 × 512 tiles with matching stems and binary semantic masks. Use PNG files for prediction and evaluation. The official GH-PGD test split contains 9,433 images. Inputs are RGB and scaled to [0,1] before the model applies SAM normalization. Paired flips and right-angle rotations are used for training. Validation is unaugmented.

## Training and prediction

Both models use 50 epochs, batch size 12, FP32, cross-entropy and AdamW with learning rate and weight decay both set to 1e-4.  The best checkpoint is selected by the highest validation standard mIoU. The three seeds are 0, 42 and 123.

From this directory, in a POSIX shell, run the following commands with your local checkpoint files under `weights/`.

```sh
set -e
for seed in 0 42 123; do
  python -B train.py --model B --seed "$seed" --data-root data --pretrained weights/sam_vit_b_01ec64.pth --output-root runs
  python -B train.py --model L --seed "$seed" --data-root data --pretrained weights/sam_vit_l_0b3195.pth --output-root runs
done

for model in B L; do
  for seed in 0 42 123; do
    run="runs/SAM-$model/Seed_$seed"
    python -B predict.py --model "$model" --seed "$seed" --data-root data --checkpoint "$run/checkpoints/best_model.pth" --output "$run/predict"
  done
done
```

Prediction uses channel argmax at 512 × 512 and saves 0/255 PNGs to `raw_masks` and `masks`. The latter uses Common post-processing. Common converts to Boolean, fills holes and removes foreground components smaller than 30 pixels using 4-connectivity. Prediction reads only the RGB tiles. Keep the prediction manifest alongside its masks.

## Evaluation

```sh
python -B evaluate.py --model B --data-root data --prediction-root runs/SAM-B --output results/SAM-B
python -B evaluate.py --model L --data-root data --prediction-root runs/SAM-L --output results/SAM-L
```

The evaluator checks file pairing and reports raw and Common results separately. It preserves the original pixel, boundary and object metric calculations, including the original empty-mask and NaN rules. Metrics include foreground (PG) IoU, mIoU, Precision, Recall, F1, Boundary IoU, HD95, ASSD, MED2, Object-F1, MAE, RMSE, GOC, GUC and GTC. The reference and prediction objects are 8-connected components of their binary semantic masks. Object-F1 uses Hungarian assignment followed by an IoU threshold of 0.5. MED2 uses its own overlap-based correspondence and averages defined per-image values. The output includes per-seed scores and the mean and sample standard deviation (ddof=1) over the three seeds. IoU and F1 are stored as fractions. Use the Common row for the Common protocol.

This repository provides training, prediction, and evaluation workflows for GH-PGD.

## Acknowledgments and License

This implementation builds on [Segment Anything](https://github.com/facebookresearch/segment-anything) and [Mult-scale-SAM](https://github.com/mint0126/Mult-scale-SAM). The original SAM components are copyright Meta Platforms, Inc. and affiliates. The model modules and entry points were consolidated for this release. See [LICENSE](LICENSE) for the Apache License 2.0.
