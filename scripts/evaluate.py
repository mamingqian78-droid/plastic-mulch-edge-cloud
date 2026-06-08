import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ResidueSegDataset, StageTransform
from src.models import build_student, build_teacher
from src.pipeline import EdgeCloudPipeline, InferenceConfig, make_local_cloud_teacher
from src.utils import BandwidthTrace, evaluate_dataset, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--mode", choices=("local", "cloud", "proposed"), default="proposed")
    p.add_argument("--student-ckpt", default=None)
    p.add_argument("--teacher-ckpt", default=None)
    p.add_argument("--teacher-id", default="nvidia/segformer-b3-finetuned-ade-512-512")
    p.add_argument("--config", default=None)
    p.add_argument("--bandwidth-csv", default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="runs/eval.json")
    return p.parse_args()


@torch.no_grad()
def eval_local(args) -> Dict[str, float]:
    student = build_student().to(args.device)
    if args.student_ckpt:
        student.load_state_dict(torch.load(args.student_ckpt, map_location=args.device))
    student.eval()

    ds = ResidueSegDataset(args.root, args.split, transform=StageTransform.for_stage(3), augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for x, y, _ in loader:
        x = x.to(args.device, non_blocking=True)
        pred = student(x)["logits"].argmax(dim=1).cpu().numpy()
        for i in range(pred.shape[0]):
            pairs.append((pred[i], y[i].numpy()))
    return evaluate_dataset(pairs).as_dict()


@torch.no_grad()
def eval_cloud(args) -> Dict[str, float]:
    teacher = build_teacher(pretrained_id=args.teacher_id).to(args.device)
    if args.teacher_ckpt:
        teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=args.device), strict=False)
    teacher.eval()

    ds = ResidueSegDataset(args.root, args.split, transform=StageTransform.for_stage(3), augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for x, y, _ in loader:
        x = x.to(args.device, non_blocking=True)
        pred = teacher(x)["logits"].argmax(dim=1).cpu().numpy()
        for i in range(pred.shape[0]):
            pairs.append((pred[i], y[i].numpy()))
    return evaluate_dataset(pairs).as_dict()


def eval_proposed(args) -> Dict[str, float]:
    if args.config is None:
        raise SystemExit("--config is required for proposed mode")
    if args.bandwidth_csv is None:
        raise SystemExit("--bandwidth-csv is required for proposed mode")

    with open(args.config) as f:
        cfg_d = yaml.safe_load(f)
    op_cfg = InferenceConfig(
        k_dense=int(cfg_d["k_dense"]),
        r_roi=float(cfg_d["r_roi"]),
        q_jpeg=int(cfg_d["q_jpeg"]),
        tau_1=float(cfg_d["tau_1"]),
        tau_2=float(cfg_d["tau_2"]),
    )

    student = build_student().to(args.device)
    if args.student_ckpt:
        student.load_state_dict(torch.load(args.student_ckpt, map_location=args.device))
    student.eval()

    teacher = build_teacher(pretrained_id=args.teacher_id).to(args.device)
    if args.teacher_ckpt:
        teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=args.device), strict=False)
    teacher.eval()
    cloud_teacher = make_local_cloud_teacher(teacher, device=args.device)

    pipe = EdgeCloudPipeline(student, cloud_teacher, op_cfg, device=args.device)

    ds = ResidueSegDataset(args.root, args.split, transform=StageTransform.for_stage(3), augment=False)
    n = len(ds)
    trace = BandwidthTrace.from_csv(args.bandwidth_csv)
    if trace.n_frames < n:
        raise SystemExit(
            f"bandwidth trace has {trace.n_frames} samples but {args.split} has {n} frames"
        )
    bws = iter(trace.samples_mbps[:n].tolist())

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        x, y, _ = ds[i]
        frame = (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        out = pipe.process(frame, next(bws))
        pairs.append((out.mask, y.numpy()))

    metrics = evaluate_dataset(pairs)
    summary = pipe.summary()
    d = metrics.as_dict()
    d.update({
        "median_e2e_ms": summary.get("median_e2e_ms", float("nan")),
        "p95_e2e_ms": summary.get("p95_e2e_ms", float("nan")),
        "fps": summary.get("fps", float("nan")),
        "offload_ratio": summary.get("offload_ratio", float("nan")),
    })
    return d


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.mode == "local":
        results = eval_local(args)
    elif args.mode == "cloud":
        results = eval_cloud(args)
    else:
        results = eval_proposed(args)

    print(f"\n--- {args.mode} | split={args.split} ---")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:30s}: {v:.4f}")
        else:
            print(f"  {k:30s}: {v}")

    with open(args.output, "w") as f:
        json.dump({"mode": args.mode, "split": args.split, "metrics": results}, f, indent=2)
    print(f"\nresults -> {args.output}")


if __name__ == "__main__":
    main()
