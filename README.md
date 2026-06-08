# plastic-mulch-edge-cloud

Reference implementation of an edge-cloud collaborative segmentation pipeline
for UAV plastic mulch residue assessment.

## Layout

```
src/
  decision/     Three-factor offloading decision (EWMA, entropy, motion, dispatch)
  models/       STDC2-Tiny student, SegFormer-B3 teacher, composite loss
  optim/        NSGA-II with knee selection
  pipeline/     End-to-end inference, temporal fusion, ROI extraction
  data/         Segmentation dataset loader
  utils/        Metrics, bandwidth-trace loader, seeding
scripts/        Training, evaluation, NSGA-II driver
configs/        Operating-point YAMLs
tests/          Algorithm invariants (pytest)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

```
<root>/
  images/   <id>.{jpg,png,tif}
  masks/    <id>.png        # 0 = background, 1 = residue, 255 = ignore
  splits/   train.txt val.txt test.txt
```

## Train

Stage 2 — China-PMF-10 satellite refinement (CE + Dice):

```bash
python scripts/train_stage2_satellite.py \
    --root /data/china-pmf-10 \
    --output runs/stage2 \
    --epochs 30 --lr 1e-4 --batch-size 16
```

Stage 3 — UAV fine-tuning with attention-guided distillation:

```bash
python scripts/train_stage3_uav.py \
    --root /data/uav-residue \
    --stage2-weights runs/stage2/stage2_best.pt \
    --output runs/stage3 \
    --epochs 100 --lr-init 5e-5 --lr-final 5e-6 --batch-size 8
```

Pass `--no-distill` to ablate the distillation term.

## Evaluate

```bash
# student only
python scripts/evaluate.py --root /data/uav-residue --split test --mode local \
    --student-ckpt runs/stage3/stage3_best.pt --output runs/eval_local.json

# teacher only
python scripts/evaluate.py --root /data/uav-residue --split test --mode cloud \
    --teacher-ckpt runs/stage3/teacher_best.pt --output runs/eval_cloud.json

# full pipeline (requires bandwidth trace recorded from link emulator)
python scripts/evaluate.py --root /data/uav-residue --split test --mode proposed \
    --student-ckpt runs/stage3/stage3_best.pt \
    --teacher-ckpt runs/stage3/teacher_best.pt \
    --config configs/pareto_balanced.yaml \
    --bandwidth-csv traces/<your-trace>.csv \
    --output runs/eval_balanced.json
```

## NSGA-II Pareto search

```bash
python scripts/run_nsga2.py \
    --student-ckpt runs/stage3/stage3_best.pt \
    --teacher-ckpt runs/stage3/teacher_best.pt \
    --benchmark-root /data/uav-residue \
    --bandwidth-csv traces/<your-trace>.csv \
    --population 100 --generations 200 \
    --output runs/nsga2
```

Outputs `front.csv`, `hv_history.csv`, and `operating_points.json`.

## Tests

```bash
pytest tests/
```
