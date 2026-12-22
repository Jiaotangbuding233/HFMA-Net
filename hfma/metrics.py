"""Full-reference RGB metrics on floating-point images, averaged per image."""

import math

import torch
import torch.nn.functional as F


def scores(pred, target):
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[0] != 1:
        raise ValueError("Expected one aligned pair in NCHW format")
    x, y = pred.clamp(0, 1), target.clamp(0, 1)
    mse = F.mse_loss(x, y).item()
    psnr = -10 * math.log10(mse) if mse else 100.0
    kernel = x.new_tensor([math.exp(-i * i / 4.5) for i in range(-5, 6)])
    kernel = kernel / kernel.sum()
    window = torch.outer(kernel, kernel).expand(x.size(1), 1, 11, 11).contiguous()

    def blur(z):
        return F.conv2d(z, window, padding=5, groups=x.size(1))

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx.square()
    vy = blur(y * y) - my.square()
    cov = blur(x * y) - mx * my
    numerator = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)
    denominator = (mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2)
    return psnr, (numerator / denominator).mean().item()
