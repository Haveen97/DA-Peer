"""PyTorch implementation of the DA-Peer architecture."""
import torch
from torch import nn
import torch.nn.functional as F
from .config import R

class DAPeer(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        # Original feature encoder: 32 -> 24
        self.enc = nn.Linear(32, 24)

        # Adaptive gates: 8 channels
        # First 4: Behavior Memory
        # Last 4: Destination Memory
        self.gate = nn.Linear(24, R)

        # Learnable memory timescales
        self.log_tau = nn.Parameter(torch.linspace(-1, 7, R))

        # Dual-view adaptive fusion
        # Input: 6 memory statistics
        # Output: 4 fused features
        self.fusion = nn.Linear(6, 4)

        # Residual readout:
        # 24 encoder features + 4 fused memory features
        self.head = nn.Sequential(
            nn.Linear(28, 14),
            nn.SiLU(),
            nn.Linear(14, num_classes)
        )

    def encode(self, x):

        z = F.silu(self.enc(x))

        g = torch.sigmoid(self.gate(z))

        return z, g

    def tau(self):
        return self.log_tau.clamp(-5, 12).exp()

    def readout(self, z, s, mb, vb_sum, md, vd_sum):

        # Normalize behavior memory
        vb = vb_sum / mb.clamp_min(1e-12)

        # Normalize destination memory
        vd = vd_sum / md.clamp_min(1e-12)

        # Behavior-memory statistics
        behavior_stats = torch.cat([
            torch.log1p(mb),
            F.cosine_similarity(
                z, vb, dim=-1
            ).unsqueeze(-1),
            vb.square().mean(-1, keepdim=True)
        ], dim=-1)

        # Destination-memory statistics
        destination_stats = torch.cat([
            torch.log1p(md),
            F.cosine_similarity(
                s, vd, dim=-1
            ).unsqueeze(-1),
            vd.square().mean(-1, keepdim=True)
        ], dim=-1)

        # Dual-view memory statistics
        memory_stats = torch.cat([
            behavior_stats,
            destination_stats
        ], dim=-1)

        # Adaptive fusion of two memory views
        fused_memory = F.silu(self.fusion(memory_stats))

        # Residual connection: original z is preserved
        representation = torch.cat([
            z, fused_memory
        ], dim=-1)

        return self.head(representation)

    def forward(self, x, s, dt, valid):

        z, g = self.encode(x)

        # Cumulative time and pairwise lag
        clock = dt.double().cumsum(1)

        lag = (
            clock[:, :, None] -
            clock[:, None, :]
        ).clamp_min(0).float()

        # Strict causal mask: only previous valid samples
        ordered = (
            torch.ones_like(
                lag, dtype=torch.bool
            ).tril(-1)
            & valid[:, None, :]
            & valid[:, :, None]
        )

        # Learnable multi-scale decay
        decay = (
            -lag.unsqueeze(-1) / self.tau()
        ).exp()

        # Pairwise adaptive gates
        gate_pairs = (
            g[:, :, None, :] *
            g[:, None, :, :]
        )

        # Full memory weights
        weights = (
            decay *
            gate_pairs *
            ordered.unsqueeze(-1)
        )

        # -------------------------------------
        # View 1: Behavior Memory (channels 0:4)
        # -------------------------------------
        behavior_weights = weights[..., :4].sum(-1)

        mb = behavior_weights.sum(
            dim=-1, keepdim=True
        )

        vb_sum = behavior_weights @ z

        # -------------------------------------
        # View 2: Destination Memory (channels 4:8)
        # -------------------------------------
        destination_weights = weights[..., 4:].sum(-1)

        md = destination_weights.sum(
            dim=-1, keepdim=True
        )

        vd_sum = destination_weights @ s

        # -------------------------------------
        # Dual-view fusion + residual readout
        # -------------------------------------
        return self.readout(
            z, s,
            mb, vb_sum,
            md, vd_sum
        )
