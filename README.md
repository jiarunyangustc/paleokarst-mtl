# paleokarst-mtl

Training code for the paper

> **Geology-Informed Data and Network Design for Multitask Detection of Paleokarst Caves, Channels, Strike-Slip Faults, and En Echelon Faults**

The method detects three kinds of paleokarst targets in 3-D post-stack seismic data, and each target gets a task whose form follows its geological setting:

| Target | Geological setting | Task |
|---|---|---|
| Caves | isolated bodies in the limestone | voxel-wise segmentation (voxel head) |
| Channels | incise along the unconformity, one channel per trace | per-trace existence, top and thickness relative to the unconformity (heightfield head, rendered back to a volume) |
| Strike-slip and shallow en echelon faults | near-vertical, small throw | layer-wise detection on unconformity-flattened amplitude and coherence (2-D U-Net), then cross-layer linking (3-D U-Net) |

The cave and channel heads share one SwinUNETR backbone (the *cave-channel task branch*); the faults have their own two-stage *fault task branch*.

This repository contains the **training code only**. The synthetic training data and trained network weights are available from the authors upon reasonable request.

## Layout

```
cave_channel/
  model.py           SwinUNETR backbone + voxel head + heightfield head, differentiable rendering
  losses.py          L = L_vox + L_m + L_r + 0.5 L_h + 0.02 L_s (hard negatives in fault zones)
  data.py            training blocks, gain / lateral amplitude / realistic-noise augmentation
  pretrain_voxel.py  step 1: voxel network (background / cave / channel) from pretrained SwinUNETR weights
  train.py           step 2: multitask training with the heightfield head
fault/
  flatten.py         unconformity-flattened amplitude, discontinuity and validity; per-level labels
  prep.py            builds the flattened training stacks for all volumes
  train_stage1.py    stage 1: layer-wise 2-D U-Net (also the out-of-fold runs for stage 2)
  train_stage2.py    stage 2: cross-layer 3-D U-Net on the stage-1 level-map cube
  common.py          shared settings and loss
tools/
  make_toy_data.py   random volumes in the expected format, to check that everything runs
```

## Requirements

Python 3.9+, a CUDA GPU, and

```
pip install -r requirements.txt
```

The code was developed with PyTorch 2.x and MONAI 1.3.0. The SwinUNETR initialization uses the self-supervised SwinUNETR-tiny weights of Tang et al. (2022), `swin_unetr.tiny_5000ep_f12_lr2e-4_pretrained.pt`, distributed by MONAI ([Project-MONAI/MONAI-extra-test-data, release 0.8.1](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1)).

## Data format

One `.npz` file per synthetic volume, listed by name (one per line) in `train.txt`, `valid.txt` and `all.txt`. Z is time (samples), X and Y are traces; all volumes of a dataset have the same size (at least 250 x 400 x 400 for the default crops).

| Array | Shape | Type | Used by | Content |
|---|---|---|---|---|
| `seis` | (Z, X, Y) | float32 | both | amplitude |
| `top` | (X, Y) | float32 | both | unconformity, in samples from the first sample |
| `label` | (Z, X, Y) | uint8 | cave-channel | 0 background, 1 cave, 2 channel |
| `hard_neg` | (X, Y) | uint8 | cave-channel | map-view footprint of all synthetic faults dilated by two traces (`cave_channel.data.fault_footprint`); background voxels there are weighted 20 times in the loss |
| `fault` | (Z, X, Y) | uint8 | fault | 1 strike-slip fault (target), 2 other fault (ignored) |
| `echelon` | (X, Y) | uint8 | fault | optional; 1 boundary of an en echelon segment with vertical offset, 2 boundary of a segment without offset |
| `fault_ignore` | (X, Y) | uint8 | fault | optional; map-view footprint ignored on all levels |

`python tools/make_toy_data.py --out toy --n 4` writes four random volumes in this format (they only exercise the code).

## Training

Run from the repository root. Each network was trained with three seeds (`--seed 0 1 2`) in the paper.

**Cave-channel task branch**

```
# step 1: voxel network (100 epochs, Adam 1e-4, batch 2)
python -m cave_channel.pretrain_voxel --data DATA --train train.txt --valid valid.txt \
    --init swin_unetr.tiny_5000ep_f12_lr2e-4_pretrained.pt --out runs/voxel_s0 --seed 0

# step 2: multitask training (40 epochs, Adam 5e-5 backbone / 5e-4 head, batch 1 x 2 accumulation)
python -m cave_channel.train --data DATA --train train.txt --valid valid.txt \
    --init runs/voxel_s0/best.pth --out runs/cave_channel_s0 --seed 0
```

**Fault task branch**

```
# flattened stacks (70 levels, -136..+140 samples relative to the unconformity)
python -m fault.prep --data DATA --list all.txt --out prep

# stage 1: layer-wise 2-D U-Net (60 epochs, Adam 2e-4, 384 x 384 crops, batch 8)
python -m fault.train_stage1 --prep prep --train train.txt --valid valid.txt --out runs/stage1_s0 --seed 0

# out-of-fold stage-1 networks; they write prep/p1.npy and prep/p1q.npy, the training input of stage 2
python -m fault.train_stage1 --prep prep --train train.txt --valid valid.txt --out runs/stage1_f0 --fold 0
python -m fault.train_stage1 --prep prep --train train.txt --valid valid.txt --out runs/stage1_f1 --fold 1

# stage 2: cross-layer 3-D U-Net (40 epochs, Adam 2e-4, 48 x 160 x 160 crops, batch 4)
python -m fault.train_stage2 --prep prep --train train.txt --valid valid.txt --out runs/stage2_s0 --seed 0
```

Every script saves `best.pth` (best validation score) and `last.pth`; the paper uses `best.pth` of the cave-channel branch and `last.pth` of both fault stages.

## Citation

The citation will be added when the paper is published.

## License

MIT, see [LICENSE](LICENSE).
