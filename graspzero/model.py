# model.py — exact architecture matching your checkpoint
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

class LoRALinear(nn.Module):
    def __init__(self, original, rank=8):
        super().__init__()
        self.original = original
        self.lora_A = nn.Linear(original.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False)
    def forward(self, x):
        return self.original(x) + self.lora_B(self.lora_A(x))

class AffordanceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(384, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU()
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU()
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU()
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU()
        )
        self.output_head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x = F.interpolate(self.block1(x), scale_factor=2,
                          mode='bilinear', align_corners=False)
        x = F.interpolate(self.block2(x), scale_factor=2,
                          mode='bilinear', align_corners=False)
        x = F.interpolate(self.block3(x), scale_factor=2,
                          mode='bilinear', align_corners=False)
        x = F.interpolate(self.block4(x), scale_factor=2,
                          mode='bilinear', align_corners=False)
        return self.output_head(x)

class GraspZeroModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Dinov2Model.from_pretrained(
            "facebook/dinov2-small"
        )
        for layer_idx in range(8, 12):
            layer = self.backbone.encoder.layer[layer_idx]
            attn  = layer.attention.attention
            attn.query = LoRALinear(attn.query)
            attn.key   = LoRALinear(attn.key)
            attn.value = LoRALinear(attn.value)
        self.decoder = AffordanceDecoder()

    def forward(self, x):
        outputs = self.backbone(x)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        B, N, C = patch_tokens.shape
        H = W = int(N ** 0.5)
        patch_tokens = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
        return self.decoder(patch_tokens)