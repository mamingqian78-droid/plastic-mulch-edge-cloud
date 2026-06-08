import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ResidueSegDataset, StageTransform
from src.models import build_student
from src.models.losses import build_loss_for_stage
from src.utils import evaluate_dataset, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-weights", default=None)
    return p.parse_args()


def train_one_epoch(model, loader, loss_fn, optim, device: str) -> Dict[str, float]:
    model.train()
    sums = {"total": 0.0, "ce": 0.0, "dice": 0.0}
    n = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        if out["logits"].shape[-2:] != y.shape[-2:]:
            out["logits"] = F.interpolate(out["logits"], size=y.shape[-2:], mode="bilinear", align_corners=False)
        losses = loss_fn(out, y)
        optim.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        n += 1
        for k in sums:
            if k in losses:
                sums[k] += float(losses[k])
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def validate(model, loader, device: str) -> Dict[str, float]:
    model.eval()
    pairs = []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x)["logits"].argmax(dim=1).cpu().numpy()
        for i in range(pred.shape[0]):
            pairs.append((pred[i], y[i].numpy()))
    return evaluate_dataset(pairs).as_dict()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    student = build_student(num_classes=2).to(args.device)
    if args.init_weights:
        sd = torch.load(args.init_weights, map_location=args.device)
        msg = student.load_state_dict(sd, strict=False)
        print(f"loaded init weights ({len(msg.missing_keys)} missing keys)")
    print(f"student parameters: {student.num_parameters() / 1e6:.2f} M")

    train_ds = ResidueSegDataset(args.root, "train", transform=StageTransform.for_stage(2), augment=True)
    val_ds = ResidueSegDataset(args.root, "val", transform=StageTransform.for_stage(2), augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    loss_fn = build_loss_for_stage(stage=2).to(args.device)
    optim = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_iou = 0.0
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(student, train_loader, loss_fn, optim, args.device)
        sched.step()
        val = validate(student, val_loader, args.device)
        print(
            f"epoch {epoch:02d} | total={tr['total']:.4f} ce={tr['ce']:.4f} dice={tr['dice']:.4f} | "
            f"val IoU={val['IoU']:.4f} F1={val['F1']:.4f}",
            flush=True,
        )

        if val["IoU"] > best_iou:
            best_iou = val["IoU"]
            torch.save(student.state_dict(), os.path.join(args.output, "stage2_best.pt"))
    torch.save(student.state_dict(), os.path.join(args.output, "stage2_last.pt"))
    print(f"best val IoU = {best_iou:.4f}")


if __name__ == "__main__":
    main()
