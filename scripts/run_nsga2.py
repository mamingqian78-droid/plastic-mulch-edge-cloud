import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.optim import DecisionSpace, NSGA2Config, pick_operating_points, run_nsga2
from src.utils import set_seed


def make_pipeline_objective(
    student_ckpt: str,
    teacher_ckpt: str,
    benchmark_root: str,
    bandwidth_csv: str,
    n_eval_frames: int,
    device: str,
) -> Callable[[np.ndarray], Tuple[float, float]]:
    import torch
    from torch.utils.data import DataLoader

    from src.data import ResidueSegDataset, StageTransform
    from src.models import build_student, build_teacher
    from src.pipeline import EdgeCloudPipeline, InferenceConfig, make_local_cloud_teacher
    from src.utils import evaluate_dataset

    bws = np.loadtxt(bandwidth_csv, delimiter=",").astype(float).flatten().tolist()
    if len(bws) < n_eval_frames:
        raise SystemExit(f"bandwidth trace has {len(bws)} samples; need at least {n_eval_frames}")

    student = build_student().to(device)
    student.load_state_dict(torch.load(student_ckpt, map_location=device))
    student.eval()

    teacher = build_teacher().to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device), strict=False)
    teacher.eval()
    cloud_teacher = make_local_cloud_teacher(teacher, device=device)

    ds = ResidueSegDataset(benchmark_root, "val", transform=StageTransform.for_stage(3), augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    frames = []
    for i, (x, y, _) in enumerate(loader):
        if i >= n_eval_frames:
            break
        frame_np = (x[0].permute(1, 2, 0).numpy() * 255.0).astype("uint8")
        gt_np = y[0].numpy()
        frames.append((frame_np, gt_np))
    if len(frames) < n_eval_frames:
        raise SystemExit(f"benchmark val split has {len(frames)} frames; need {n_eval_frames}")

    def f(x: np.ndarray) -> Tuple[float, float]:
        cfg = InferenceConfig.from_vector(x)
        pipe = EdgeCloudPipeline(student, cloud_teacher, cfg, device=device)
        preds = []
        for (frame_np, _), b in zip(frames, bws[:n_eval_frames]):
            out = pipe.process(frame_np, b)
            preds.append(out.mask)
        pairs = [(p, gt) for (_, gt), p in zip(frames, preds)]
        metrics = evaluate_dataset(pairs)
        return metrics.iou, pipe.summary().get("median_e2e_ms", float("inf"))

    return f


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="runs/nsga2")
    p.add_argument("--population", type=int, default=100)
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--student-ckpt", required=True)
    p.add_argument("--teacher-ckpt", required=True)
    p.add_argument("--benchmark-root", required=True)
    p.add_argument("--bandwidth-csv", required=True)
    p.add_argument("--n-eval-frames", type=int, default=60)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    objective = make_pipeline_objective(
        student_ckpt=args.student_ckpt,
        teacher_ckpt=args.teacher_ckpt,
        benchmark_root=args.benchmark_root,
        bandwidth_csv=args.bandwidth_csv,
        n_eval_frames=args.n_eval_frames,
        device=args.device,
    )

    space = DecisionSpace()
    cfg = NSGA2Config(population=args.population, generations=args.generations)
    result = run_nsga2(objective=objective, space=space, config=cfg, seed=args.seed, verbose=True)

    front_X = result.final_X[result.front_indices]
    front_F = result.raw_F[result.front_indices]
    csv_path = os.path.join(args.output, "front.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(space.names) + ["mIoU", "latency_ms"])
        for x, (miou, lat) in zip(front_X, front_F):
            w.writerow(list(x) + [float(miou), float(lat)])
    print(f"wrote {len(front_X)} Pareto points -> {csv_path}")

    hv_path = os.path.join(args.output, "hv_history.csv")
    with open(hv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "hypervolume"])
        for gen, hv in enumerate(result.hv_history):
            w.writerow([gen, float(hv)])
    print(f"wrote hypervolume trace -> {hv_path}")

    lat_pt, bal_pt, acc_pt = pick_operating_points(front_X, front_F)
    op_path = os.path.join(args.output, "operating_points.json")
    with open(op_path, "w") as f:
        json.dump(
            {
                op.label: {"x": op.x.tolist(), "mIoU": op.miou, "latency_ms": op.latency_ms}
                for op in (lat_pt, bal_pt, acc_pt)
            },
            f,
            indent=2,
        )
    print(f"wrote operating points -> {op_path}")

    print("\n--- summary ---")
    for op in (lat_pt, bal_pt, acc_pt):
        print(
            f"{op.label:20s} | mIoU={op.miou:.4f} | L_E2E={op.latency_ms:7.1f} ms | "
            f"x={np.round(op.x, 3).tolist()}"
        )


if __name__ == "__main__":
    main()
