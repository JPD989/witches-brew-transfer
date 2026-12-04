"""CIFAR-10 loading.

Design choice: CIFAR-10 is small (50k images of 3x32x32), so we load the whole dataset once as a
normalised float tensor and keep it on the GPU (~600 MB). Mini-batches are then just index
slices, which is much faster than a PyTorch DataLoader with PIL images, and it makes adding the
poison perturbation to the right images trivial.

The images are processed exactly like the official code (forest/data/datasets.py):
    ToTensor()  ->  x / 255 in [0, 1]
    Normalize(CIFAR10_MEAN, CIFAR10_STD)
All perturbations Delta are therefore stored in *normalised* units, as in the official code.
"""

import os

import numpy as np
import torch

from .config import CIFAR10_MEAN, CIFAR10_STD, CIFAR10_CLASSES


class CIFAR10Data:
    """Container for the (normalised) CIFAR-10 train and test tensors.

    Attributes
    ----------
    train_x, test_x : float tensors (N, 3, 32, 32), normalised, on `device`
    train_y, test_y : long tensors (N,), on `device`
    mean, std       : tensors of shape (1, 3, 1, 1), on `device`
    classes         : list of class names
    """

    def __init__(self, train_x, train_y, test_x, test_y, device, classes=CIFAR10_CLASSES):
        self.device = device
        self.classes = list(classes)
        self.mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
        self.train_x = self.normalize(train_x.to(device))
        self.train_y = train_y.to(device)
        self.test_x = self.normalize(test_x.to(device))
        self.test_y = test_y.to(device)

    # ---- conversions between [0,1] pixels and normalised inputs -------------------------
    def normalize(self, x01):
        return (x01 - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

    def eps_normalized(self, eps):
        """The l_inf bound eps (given in 0..255 units) expressed in normalised units, per channel."""
        return eps / 255 / self.std

    @property
    def num_classes(self):
        return len(self.classes)

    def __repr__(self):
        return (f'CIFAR10Data(train={tuple(self.train_x.shape)}, test={tuple(self.test_x.shape)}, '
                f'device={self.device})')


def load_cifar10(data_path='~/data', device='cpu', download=True):
    """Load CIFAR-10 with torchvision and convert it to tensors.

    Without internet access, download `cifar-10-python.tar.gz` from
    https://www.cs.toronto.edu/~kriz/cifar.html and extract it into `data_path`
    (you should then have `data_path/cifar-10-batches-py/`).
    """
    import torchvision  # imported here so the rest of the package works without torchvision

    data_path = os.path.expanduser(data_path)
    train = torchvision.datasets.CIFAR10(root=data_path, train=True, download=download)
    test = torchvision.datasets.CIFAR10(root=data_path, train=False, download=download)

    def to_tensor(dataset):
        # dataset.data is a uint8 numpy array (N, 32, 32, 3) in the canonical order of the dataset.
        x = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).float() / 255.0
        y = torch.tensor(dataset.targets, dtype=torch.long)
        return x, y

    train_x, train_y = to_tensor(train)
    test_x, test_y = to_tensor(test)
    return CIFAR10Data(train_x, train_y, test_x, test_y, device=device, classes=train.classes)


def make_fake_cifar10(n_train=2000, n_test=500, device='cpu', seed=0):
    """A small synthetic CIFAR-10-shaped dataset, only used for smoke tests (`--fake_data`).

    Each class gets its own colour and a blob at a class-dependent position, plus noise, so a
    network can learn it in a couple of epochs. It lets us test the full pipeline without
    downloading CIFAR-10.
    """
    gen = torch.Generator().manual_seed(seed)

    def make(n):
        y = torch.arange(n) % 10
        y = y[torch.randperm(n, generator=gen)]
        x = 0.15 * torch.rand(n, 3, 32, 32, generator=gen) + 0.35
        colours = torch.rand(10, 3, generator=gen)
        for c in range(10):
            idx = (y == c).nonzero().flatten()
            row, col = 4 + 2 * (c // 5) * 6, 3 + (c % 5) * 5
            x[idx, :, row:row + 8, col:col + 8] = colours[c].view(1, 3, 1, 1)
        return x.clamp(0, 1), y

    train_x, train_y = make(n_train)
    test_x, test_y = make(n_test)
    return CIFAR10Data(train_x, train_y, test_x, test_y, device=device)


def make_digits_dataset(device='cpu', n_train=1500, seed=0):
    """The 1797 handwritten digits shipped with scikit-learn (8x8 grey images), upsampled to
    3x32x32 so that the CIFAR-10 code runs unchanged. A tiny *real* dataset, used to check on a
    CPU that the attack actually works before spending GPU hours (`--dataset digits`).
    Needs `pip install scikit-learn`.
    """
    from sklearn.datasets import load_digits
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16.0          # (N, 1, 8, 8) in [0, 1]
    x = torch.nn.functional.interpolate(x, size=32, mode='bilinear', align_corners=False).clamp(0, 1)
    x = x.repeat(1, 3, 1, 1)
    y = torch.tensor(digits.target, dtype=torch.long)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    x, y = x[order], y[order]
    return CIFAR10Data(x[:n_train], y[:n_train], x[n_train:], y[n_train:], device=device,
                       classes=[str(i) for i in range(10)])


def get_data(args, device):
    """Load real CIFAR-10 (default), the scikit-learn digits, or the synthetic stand-in."""
    dataset = getattr(args, 'dataset', 'cifar10')
    if getattr(args, 'fake_data', False) or dataset == 'synthetic':
        return make_fake_cifar10(device=device)
    if dataset == 'digits':
        return make_digits_dataset(device=device)
    return load_cifar10(args.data_path, device=device, download=not getattr(args, 'no_download', False))


def labels_as_numpy(y):
    return y.detach().cpu().numpy().astype(np.int64)
