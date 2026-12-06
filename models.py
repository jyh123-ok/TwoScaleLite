import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Fixed coarse lead geometry: [limb/chest, frontal angle x/y, chest progression, lateralness].
LEAD_GEOMETRY = torch.tensor([
    [1,  1.00,  0.00, 0.00, 0.00],  # I
    [1,  0.50,  0.87, 0.00, 0.00],  # II
    [1, -0.50,  0.87, 0.00, 0.00],  # III
    [1, -0.87, -0.50, 0.00, 0.00],  # aVR
    [1,  0.87, -0.50, 0.00, 0.00],  # aVL
    [1,  0.00,  1.00, 0.00, 0.00],  # aVF
    [0,  0.00,  0.00, 0.05, 0.00],
    [0,  0.00,  0.00, 0.20, 0.10],
    [0,  0.00,  0.00, 0.40, 0.25],
    [0,  0.00,  0.00, 0.60, 0.50],
    [0,  0.00,  0.00, 0.80, 0.75],
    [0,  0.00,  0.00, 1.00, 1.00],
], dtype=torch.float32)


class ResBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels), nn.GELU(),
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv1d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class SourceAdaptiveStem(nn.Module):
    """Source-lead gated temporal filters for narrow QRS and broader P/T morphology."""
    def __init__(self, width):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(1, width, kernel, padding=kernel // 2) for kernel in (5, 15, 31)])
        self.gates = nn.Embedding(12, 3)
        nn.init.zeros_(self.gates.weight)

    def forward(self, waveform, source_index):
        weights = torch.softmax(self.gates(source_index), dim=-1)
        features = torch.stack([branch(waveform) for branch in self.branches], dim=1)
        return (features * weights[:, :, None, None]).sum(dim=1)


class MultiScaleEncoder(nn.Module):
    def __init__(self, width=32, source_adaptive=True):
        super().__init__()
        self.source_adaptive = bool(source_adaptive)
        self.stem = SourceAdaptiveStem(width) if self.source_adaptive else nn.Conv1d(1, width, 9, padding=4)
        self.b1 = nn.Sequential(ResBlock(width, 1), ResBlock(width, 2))
        self.down1 = nn.Conv1d(width, width * 2, 6, stride=2, padding=2)
        self.b2 = nn.Sequential(ResBlock(width * 2, 1), ResBlock(width * 2, 3))
        self.down2 = nn.Conv1d(width * 2, width * 3, 6, stride=2, padding=2)
        self.b3 = nn.Sequential(ResBlock(width * 3, 2), ResBlock(width * 3, 5))
        self.fuse = nn.Sequential(nn.Conv1d(width * 6, width * 2, 1), nn.GroupNorm(8, width * 2), nn.GELU())
        self.out_channels = width * 2

    def forward(self, waveform, source_index):
        stem = self.stem(waveform, source_index) if self.source_adaptive else self.stem(waveform)
        f1 = self.b1(stem)
        f2 = self.b2(self.down1(f1))
        f3 = self.b3(self.down2(f2))
        length = waveform.shape[-1]
        return self.fuse(torch.cat([f1, F.interpolate(f2, length, mode="linear", align_corners=False),
                                    F.interpolate(f3, length, mode="linear", align_corners=False)], dim=1))


class MorphologyRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.k3 = nn.Conv1d(12, 12, 3, padding=1, groups=12)
        self.k9 = nn.Conv1d(12, 12, 9, padding=4, groups=12)
        self.k25 = nn.Conv1d(12, 12, 25, padding=12, groups=12)
        self.mix = nn.Sequential(nn.Conv1d(36, 32, 1), nn.GELU(), nn.Conv1d(32, 12, 1))

    def forward(self, x):
        return x + self.mix(torch.cat([self.k3(x), self.k9(x), self.k25(x)], dim=1))


class TopologyConditionedDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer("geometry", LEAD_GEOMETRY)
        self.identity = nn.Embedding(12, 8)
        pair_dim = 5 * 3 + 8 * 2
        self.weight_net = nn.Sequential(nn.Linear(pair_dim, 96), nn.GELU(), nn.Linear(96, channels + 2))
        self.refiner = MorphologyRefiner()

    def forward(self, features, source_waveform, source_index):
        batch, channels, _ = features.shape
        src_geo = self.geometry[source_index]
        tgt_geo = self.geometry[None].expand(batch, -1, -1)
        src_geo = src_geo[:, None, :].expand(-1, 12, -1)
        src_id = self.identity(source_index)[:, None, :].expand(-1, 12, -1)
        tgt_ids = self.identity.weight[None].expand(batch, -1, -1)
        pair = torch.cat([src_geo, tgt_geo, tgt_geo - src_geo, src_id, tgt_ids], dim=-1)
        params = self.weight_net(pair)
        weights = torch.tanh(params[..., :channels]) / math.sqrt(channels)
        bias = params[..., channels:channels + 1]
        skip = params[..., channels + 1:channels + 2]
        pred = torch.einsum("btc,bcl->btl", weights, features) + bias
        pred = pred + skip * source_waveform
        return self.refiner(pred)


class SharedDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.head = nn.Sequential(nn.Conv1d(channels, channels, 5, padding=2), nn.GELU(), nn.Conv1d(channels, 12, 1))
        self.refiner = MorphologyRefiner()

    def forward(self, features, source_waveform, source_index):
        return self.refiner(self.head(features))


class LimbPhysicsProjection(nn.Module):
    """Project limb leads onto the exact two-dimensional Einthoven/Goldberger subspace."""
    def __init__(self):
        super().__init__()
        a = torch.tensor([[1., 0.], [0., 1.], [-1., 1.], [-.5, -.5], [1., -.5], [-.5, 1.]])
        self.register_buffer("a", a)
        self.register_buffer("pinv", torch.linalg.pinv(a))
        self.register_buffer("normal_inv", torch.linalg.inv(a.T @ a))

    def forward(self, pred, observed, source_index):
        limb = pred[:, :6]
        latent = torch.einsum("ij,bjt->bit", self.pinv, limb)
        # Equality-constrained correction exactly preserves an observed limb lead.
        for lead in range(6):
            selected = source_index == lead
            if not selected.any():
                continue
            a_lead = self.a[lead].to(latent.dtype)
            direction = (self.normal_inv @ self.a[lead]).to(latent.dtype)
            denominator = a_lead @ direction
            current = torch.einsum("i,bit->bt", a_lead, latent[selected])
            delta = ((observed[selected, lead] - current) / denominator).to(latent.dtype)
            latent[selected] = latent[selected] + direction[None, :, None] * delta[:, None, :]
        consistent = torch.einsum("ij,bjt->bit", self.a, latent)
        return torch.cat([consistent, pred[:, 6:]], dim=1)


class PhysioTopoFormer(nn.Module):
    def __init__(self, width=32, use_topology=True, use_projection=True):
        super().__init__()
        self.encoder = MultiScaleEncoder(width, source_adaptive=use_topology)
        channels = self.encoder.out_channels
        self.source_film = nn.Sequential(nn.Embedding(12, channels * 2))
        self.decoder = TopologyConditionedDecoder(channels) if use_topology else SharedDecoder(channels)
        self.projection = LimbPhysicsProjection() if use_projection else None

    def forward(self, observed, mask, source_index):
        waveform = observed.sum(dim=1, keepdim=True)
        features = self.encoder(waveform, source_index)
        scale, shift = self.source_film[0](source_index).chunk(2, dim=-1)
        features = features * (1 + 0.2 * torch.tanh(scale)[:, :, None]) + shift[:, :, None]
        pred = self.decoder(features, waveform, source_index)
        if self.projection is not None:
            pred = self.projection(pred, observed, source_index)
        return pred * (1 - mask[:, :, None]) + observed


class ConvUNetBaseline(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(24, width, 9, padding=4), ResBlock(width),
                                 nn.Conv1d(width, width * 2, 6, 2, 2), ResBlock(width * 2, 2),
                                 nn.Conv1d(width * 2, width * 3, 6, 2, 2), ResBlock(width * 3, 3))
        self.dec = nn.Sequential(nn.ConvTranspose1d(width * 3, width * 2, 6, 2, 2), nn.GELU(),
                                 ResBlock(width * 2), nn.ConvTranspose1d(width * 2, width, 6, 2, 2),
                                 nn.GELU(), ResBlock(width), nn.Conv1d(width, 12, 1))

    def forward(self, observed, mask, source_index):
        cond = torch.cat([observed, mask[:, :, None].expand_as(observed)], dim=1)
        pred = self.dec(self.enc(cond))
        if pred.shape[-1] != observed.shape[-1]:
            pred = F.interpolate(pred, observed.shape[-1], mode="linear", align_corners=False)
        return pred * (1 - mask[:, :, None]) + observed


def build_model(name, width=32):
    if name == "conv_unet":
        return ConvUNetBaseline(width)
    if name == "no_topology":
        return PhysioTopoFormer(width, use_topology=False, use_projection=True)
    if name == "no_projection":
        return PhysioTopoFormer(width, use_topology=True, use_projection=False)
    if name == "full":
        return PhysioTopoFormer(width, use_topology=True, use_projection=True)
    raise ValueError(name)
