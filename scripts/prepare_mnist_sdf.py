"""Converts MNIST (train split) to signed distance fields: saves {sdf: [N, 28, 28], labels: [N]} as npz.

    python scripts/prepare_mnist_sdf.py --root data/mnist --out data/mnist_sdf_train.npz
"""
import argparse

import numpy as np
from scipy.ndimage import distance_transform_edt
from torchvision import datasets, transforms


def image_to_sdf(img, threshold=0.5):
    mask = img > threshold
    dist_fore = distance_transform_edt(mask)
    dist_back = distance_transform_edt(~mask)
    return dist_fore - dist_back


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mnist")
    p.add_argument("--out", default="data/mnist_sdf_train.npz")
    args = p.parse_args()

    mnist = datasets.MNIST(root=args.root, train=True, download=True, transform=transforms.ToTensor())
    all_sdf, all_labels = [], []
    for i in range(len(mnist)):
        img, label = mnist[i]
        all_sdf.append(image_to_sdf(img.squeeze().numpy(), threshold=0.5))
        all_labels.append(label)
    np.savez_compressed(args.out, sdf=np.stack(all_sdf, axis=0), labels=np.array(all_labels))
    print(f"saved {args.out}")
