"""Pix2pix cho tô màu: G nhận L (1 kênh), sinh ab (2 kênh); D (PatchGAN) nhìn [L, ab].

Kiến trúc lấy nguyên từ code chính thức (pix2pix_networks.py, vendored).
A0 = đúng cấu hình paper. Các cải tiến A1–A4 sẽ được thêm ở đây qua các khoá config,
không sửa file vendored.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import pix2pix_networks as nets


def build_generator(m: dict, pretrained: bool = True) -> nn.Module:
    if m.get("netG") == "resnet34_unet":  # A1
        from .improved import ResNet34UNet

        return ResNet34UNet(pretrained=pretrained, self_attention=m.get("self_attention", False),
                            head=m.get("head", "reg"), anneal_T=m.get("anneal_T", 0.38),
                            hints=m.get("hints", False), clip_ctx=m.get("clip_ctx", False))
    return nets.define_G(1, 2, m.get("ngf", 64), m.get("netG", "unet_256"), norm=m.get("norm", "batch"),
                         use_dropout=m.get("dropout", True), init_type=m.get("init", "normal"),
                         init_gain=m.get("init_gain", 0.02))


def build_discriminator(m: dict) -> nn.Module:
    D = nets.define_D(3, m.get("ndf", 64), m.get("netD", "basic"), n_layers_D=m.get("n_layers_D", 3),
                      norm=m.get("norm_D", m.get("norm", "batch")), init_type=m.get("init", "normal"),
                      init_gain=m.get("init_gain", 0.02))
    if m.get("spectral_norm_D", False):  # A4
        from .improved import add_spectral_norm

        D = add_spectral_norm(D)
    return D


def gan_loss(mode: str = "vanilla") -> nn.Module:
    return nets.GANLoss(mode)


def set_requires_grad(net: nn.Module, flag: bool):
    for p in net.parameters():
        p.requires_grad = flag


def linear_lambda(epochs: int, epochs_decay: int):
    """LR không đổi `epochs` epoch đầu, rồi giảm tuyến tính về 0 trong `epochs_decay` epoch (như repo gốc)."""
    def f(epoch):
        return 1.0 - max(0, epoch + 1 - epochs) / float(epochs_decay + 1)
    return f


def load_generator(path, device="cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    G = build_generator(cfg["model"], pretrained=False)  # trọng số lấy từ checkpoint
    G.load_state_dict(ck["G"])
    return G.to(device), cfg
