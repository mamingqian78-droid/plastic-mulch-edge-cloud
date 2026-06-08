from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class SegFormerB3Teacher(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        pretrained_id: str = "nvidia/segformer-b3-finetuned-ade-512-512",
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_id, num_labels=num_classes, ignore_mismatched_sizes=True,
        )
        if freeze_encoder:
            for p in self.model.segformer.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> dict:
        h_in, w_in = x.shape[-2:]
        outputs = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        logits = F.interpolate(outputs.logits, size=(h_in, w_in), mode="bilinear", align_corners=False)
        feats: List[torch.Tensor] = list(outputs.hidden_states)
        return {"logits": logits, "features": feats}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x)["logits"].argmax(dim=1)

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if not trainable_only or p.requires_grad)
        return sum(p.numel() for p in params)


def build_teacher(
    num_classes: int = 2,
    pretrained_id: Optional[str] = None,
    freeze_encoder: bool = False,
) -> SegFormerB3Teacher:
    return SegFormerB3Teacher(
        num_classes=num_classes,
        pretrained_id=pretrained_id or "nvidia/segformer-b3-finetuned-ade-512-512",
        freeze_encoder=freeze_encoder,
    )
