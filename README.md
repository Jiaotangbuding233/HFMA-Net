# HFMA-Net

This repository provides the data preprocessing and evaluation utilities for **Single Image Dehazing Network Based on Hybrid Features and Multi-Guided Attention**.

We will release the full model implementation, training and inference scripts, and pretrained weights upon acceptance of the paper.

## Evaluation

```bash
python -m pip install -r requirements.txt
python evaluate.py --pred outputs/SOTS-Indoor --clear data/SOTS-Indoor/clear
```
