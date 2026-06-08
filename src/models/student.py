from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class STDCBlock(nn.Module):
    """Short-Term Dense Concatenation block (Fan et al., 2021)."""

    def __init__(self, in_ch: int, out_ch: int, num_branches: int = 4, stride: int = 1) -> None:
        super().__init__()
        if num_branches < 2:
            raise ValueError("STDC block requires at least 2 branches")
        if out_ch % (2 ** (num_branches - 1)) != 0:
            raise ValueError(f"out_ch={out_ch} must be divisible by 2^(num_branches-1)")

        self.num_branches = num_branches
        self.stride = stride

        widths: List[int] = []
        for i in range(num_branches):
            if i < num_branches - 1:
                widths.append(out_ch // (2 ** (i + 1)))
            else:
                widths.append(out_ch // (2 ** (num_branches - 1)))
        assert sum(widths) == out_ch
        self.widths = widths

        layers: List[nn.Module] = []
        c_in = in_ch
        for i, w in enumerate(widths):
            if i == 0:
                layers.append(ConvBNReLU(c_in, w, kernel=1, stride=1))
            elif i == 1 and stride > 1:
                layers.append(ConvBNReLU(c_in, w, kernel=3, stride=stride))
            else:
                layers.append(ConvBNReLU(c_in, w, kernel=3, stride=1))
            c_in = w
        self.branches = nn.ModuleList(layers)

        self.skip_down = (
            nn.AvgPool2d(kernel_size=3, stride=stride, padding=1) if stride > 1 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: List[torch.Tensor] = []
        cur = x
        for i, branch in enumerate(self.branches):
            cur = branch(cur)
            feats.append(self.skip_down(cur) if (i == 0 and self.stride > 1) else cur)
        return torch.cat(feats, dim=1)


class SobelEdge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = kx.t().contiguous()
        kernel = torch.stack([kx, ky], dim=0).unsqueeze(1)
        self.register_buffer("kernel", kernel)
        self.register_buffer("rgb_to_y", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (x * self.rgb_to_y).sum(dim=1, keepdim=True)
        g = F.conv2d(y, self.kernel, padding=1)
        mag = torch.sqrt(g.pow(2).sum(dim=1, keepdim=True) + 1e-8)
        b = mag.shape[0]
        flat = mag.view(b, -1)
        m_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        m_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        return (mag - m_min) / (m_max - m_min + 1e-6)


class BoundaryAttention(nn.Module):
    def __init__(self, feat_channels: int, hidden: int = 32) -> None:
        super().__init__()
        self.sobel = SobelEdge()
        self.embed = nn.Sequential(
            ConvBNReLU(1, hidden, kernel=3),
            ConvBNReLU(hidden, hidden, kernel=3),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(1, feat_channels, kernel_size=1, bias=False)

    def forward(self, image: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        edge = self.sobel(image)
        edge = F.interpolate(edge, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gate = self.embed(edge)
        return feat * (1.0 + gate) + self.proj(edge)


class STDC2TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 32, kernel=3, stride=2),
            ConvBNReLU(32, 64, kernel=3, stride=2),
        )
        self.stage2 = nn.Sequential(
            STDCBlock(64, 128, num_branches=4, stride=2),
            STDCBlock(128, 128, num_branches=4, stride=1),
        )
        self.stage3 = nn.Sequential(
            STDCBlock(128, 256, num_branches=4, stride=2),
            STDCBlock(256, 256, num_branches=4, stride=1),
            STDCBlock(256, 256, num_branches=4, stride=1),
        )
        self.stage4 = nn.Sequential(
            STDCBlock(256, 384, num_branches=4, stride=2),
            STDCBlock(384, 384, num_branches=4, stride=1),
        )
        self.out_channels = (64, 128, 256, 384)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.stem(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4


class STDC2TinyStudent(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.encoder = STDC2TinyEncoder()
        _, c2, c3, c4 = self.encoder.out_channels

        self.lat3 = nn.Conv2d(c3, 128, kernel_size=1)
        self.lat4 = nn.Conv2d(c4, 128, kernel_size=1)
        self.fuse23 = ConvBNReLU(c2 + 128, 128, kernel=3)
        self.fuse234 = ConvBNReLU(128 + 128, 128, kernel=3)

        self.boundary = BoundaryAttention(feat_channels=128)

        self.head = nn.Sequential(
            ConvBNReLU(128, 64, kernel=3),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict:
        h_in, w_in = x.shape[-2:]
        _, f2, f3, f4 = self.encoder(x)

        f3u = F.interpolate(self.lat3(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        fused23 = self.fuse23(torch.cat([f2, f3u], dim=1))
        f4u = F.interpolate(self.lat4(f4), size=fused23.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse234(torch.cat([fused23, f4u], dim=1))

        attended = self.boundary(x, fused)

        logits_low = self.head(attended)
        logits = F.interpolate(logits_low, size=(h_in, w_in), mode="bilinear", align_corners=False)

        return {"logits": logits, "features": [f2, f3, f4, attended], "boundary_feat": attended}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x)["logits"].argmax(dim=1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_student(num_classes: int = 2) -> STDC2TinyStudent:
    return STDC2TinyStudent(num_classes=num_classes)
