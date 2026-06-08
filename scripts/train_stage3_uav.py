import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ResidueSegDataset, StageTransform
from src.models import build_student, build_teacher
from src.models.losses import build_loss_for_stage
from src.utils import evaluate_dataset, set_seed


STUDENT_CHANNELS = [128, 256, 384, 128]
TEACHER_CHANNELS = [64, 128, 320, 512]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage2-weights", default=None)
    p.add_argument("--teacher-id", default="nvidia/segformer-b3-finetuned-ade-512-512")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr-init", type=float, default=5e-5)
    p.add_argument("--lr-final", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-distill", action="store_true")
    return p.parse_args()


def _align_student(student_out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {"logits": student_out["logits"], "features": student_out["features"]}


def _align_teacher(teacher_out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    feats = teacher_out["features"]
    if len(feats) >= 4:
        feats = list(feats[-4:])
    return {"logits": teacher_out["logits"], "features": feats}


def train_one_epoch(student, teacher, loader, loss_fn, optim, device, distill: bool):
    student.train()
    if teacher is not None:
        teacher.eval()
    sums = {"total": 0.0, "ce": 0.0, "dice": 0.0, "biou": 0.0, "kd": 0.0}
    n = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        s_out = _align_student(student(x))
        t_out = None
        if distill and teacher is not None:
            with torch.no_grad():
                t_out = _align_teacher(teacher(x))

        losses = loss_fn(s_out, y, t_out)
        optim.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        optim.step()
        n += 1
        for k in sums:
            if k in losses:
                sums[k] += float(losses[k])
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def validate(student, loader, device):
    student.eval()
    pairs = []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        pred = student(x)["logits"].argmax(dim=1).cpu().numpy()
        for i in range(pred.shape[0]):
            pairs.append((pred[i], y[i].numpy()))
    return evaluate_dataset(pairs).as_dict()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    distill = not args.no_distill

    student = build_student(num_classes=2).to(args.device)
    if args.stage2_weights:
        sd = torch.load(args.stage2_weights, map_location=args.device)
        msg = student.load_state_dict(sd, strict=False)
        print(f"loaded stage-2 weights ({len(msg.missing_keys)} missing keys)")

    teacher = None
    if distill:
        teacher = build_teacher(num_classes=2, pretrained_id=args.teacher_id).to(args.device)
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"teacher parameters: {teacher.num_parameters(False) / 1e6:.2f} M")
    print(f"student parameters: {student.num_parameters() / 1e6:.2f} M")

    train_ds = ResidueSegDataset(args.root, "train", transform=StageTransform.for_stage(3), augment=True)
    val_ds = ResidueSegDataset(args.root, "val", transform=StageTransform.for_stage(3), augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    loss_fn = build_loss_for_stage(
        stage=3,
        teacher_channels=TEACHER_CHANNELS if distill else None,
        student_channels=STUDENT_CHANNELS if distill else None,
    ).to(args.device)

    optim = torch.optim.AdamW(
        list(student.parameters()) + list(loss_fn.parameters()),
        lr=args.lr_init, weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=args.lr_final)

    best_iou = 0.0
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(student, teacher, train_loader, loss_fn, optim, args.device, distill)
        sched.step()
        val = validate(student, val_loader, args.device)
        print(
            f"epoch {epoch:03d} | total={tr['total']:.4f} ce={tr['ce']:.4f} dice={tr['dice']:.4f} "
            f"biou={tr['biou']:.4f} kd={tr['kd']:.4f} | "
            f"val IoU={val['IoU']:.4f} F1={val['F1']:.4f} BIoU={val['Boundary IoU']:.4f}",
            flush=True,
        )

        if val["IoU"] > best_iou:
            best_iou = val["IoU"]
            torch.save(student.state_dict(), os.path.join(args.output, "stage3_best.pt"))
    torch.save(student.state_dict(), os.path.join(args.output, "stage3_last.pt"))
    print(f"best val IoU = {best_iou:.4f}")


if __name__ == "__main__":
    main()
