"""Compute mean RGB PSNR and SSIM for saved dehazing results."""

import argparse
from pathlib import Path

import torch

from hfma.data import pair_images, read_image
from hfma.metrics import scores


@torch.inference_mode()
def evaluate(pred_dir, clear_dir):
    pairs = pair_images(pred_dir, clear_dir)
    total_psnr = total_ssim = 0.0
    for pred_path, clear_path in pairs:
        prediction = read_image(pred_path)
        reference = read_image(clear_path)
        if prediction.shape != reference.shape:
            raise ValueError(f"Image sizes differ for {pred_path} and {clear_path}")
        psnr, ssim = scores(prediction[None], reference[None])
        total_psnr += psnr
        total_ssim += ssim
    count = len(pairs)
    return count, total_psnr / count, total_ssim / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="Restored images")
    parser.add_argument("--clear", type=Path, required=True, help="Clear reference images")
    args = parser.parse_args()
    try:
        count, psnr, ssim = evaluate(args.pred, args.clear)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Images: {count}   PSNR: {psnr:.4f} dB   SSIM: {ssim:.6f}")


if __name__ == "__main__":
    main()
