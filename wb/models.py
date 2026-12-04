"""Network architectures used in the paper's CIFAR-10 experiments.

* ResNet18    : main model (Tables 1, 2, 8, 10). CIFAR variant: 3x3 stem conv, no max-pool
                (Appendix B.2). Same structure and initialisation as forest/victims/models.py,
                which builds it from torchvision's BasicBlock.
* ConvNet64   : the paper's "6-layer ConvNet" (Table 2): 5 conv layers of widths
                64,128,128,256,256 + a linear layer on 2304 features. (In the official code,
                'ConvNet' is the width-32 version and 'ConvNet64' the one described in the paper.)
* VGG11, MobileNetV2 : the other architectures of the benchmark (Table 3), copied from the
                official code (itself taken from kuangliu/pytorch-cifar and aks2203/poisoning-benchmark).
                Useful for transfer experiments (brew on ResNet18, train a VGG11 victim).

The parameter counts are checked in tests/test_core.py.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BRITTLE_NETS, TRAIN_DEFAULTS


# ======================================================================================
# ResNet-18 for CIFAR
# ======================================================================================
class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection (same as torchvision's BasicBlock)."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class ResNet(nn.Module):
    def __init__(self, num_blocks=(2, 2, 2, 2), base_width=64, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)

        layers, in_planes, width = [], base_width, base_width
        for stage, n in enumerate(num_blocks):
            stride = 1 if stage == 0 else 2
            blocks = []
            for b in range(n):
                blocks.append(BasicBlock(in_planes, width, stride=stride if b == 0 else 1))
                in_planes = width
            layers.append(nn.Sequential(*blocks))
            width *= 2
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(in_planes, num_classes)

        # Same initialisation as the official code (torchvision's ResNet init)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ======================================================================================
# The paper's 6-layer ConvNet (no batch norm)
# ======================================================================================
def convnet(width=64, num_classes=10):
    return nn.Sequential(OrderedDict([
        ('conv0', nn.Conv2d(3, 1 * width, kernel_size=3, padding=1)), ('relu0', nn.ReLU()),
        ('conv1', nn.Conv2d(1 * width, 2 * width, kernel_size=3, padding=1)), ('relu1', nn.ReLU()),
        ('conv2', nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1)), ('relu2', nn.ReLU()),
        ('conv3', nn.Conv2d(2 * width, 4 * width, kernel_size=3, padding=1)), ('relu3', nn.ReLU()),
        ('pool3', nn.MaxPool2d(3)),
        ('conv4', nn.Conv2d(4 * width, 4 * width, kernel_size=3, padding=1)), ('relu4', nn.ReLU()),
        ('pool4', nn.MaxPool2d(3)),
        ('flatten', nn.Flatten()),
        ('linear', nn.Linear(36 * width, num_classes)),
    ]))


# ======================================================================================
# VGG11 (kuangliu/pytorch-cifar, as in the official code)
# ======================================================================================
class VGG11(nn.Module):
    cfg = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

    def __init__(self, num_classes=10):
        super().__init__()
        layers, in_channels = [], 3
        for v in self.cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [nn.Conv2d(in_channels, v, kernel_size=3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                in_channels = v
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


# ======================================================================================
# MobileNetV2 for CIFAR (aks2203/poisoning-benchmark, as in the official code, without the
# unused dropout options)
# ======================================================================================
class InvertedResidual(nn.Module):
    def __init__(self, in_planes, out_planes, expansion, stride):
        super().__init__()
        self.stride = stride
        planes = expansion * in_planes
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, groups=planes, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)
        self.shortcut = nn.Sequential()
        if stride == 1 and in_planes != out_planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
                                          nn.BatchNorm2d(out_planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return out + self.shortcut(x) if self.stride == 1 else out


class MobileNetV2(nn.Module):
    cfg = [(1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        blocks, in_planes = [], 32
        for expansion, out_planes, num_blocks, stride in self.cfg:
            for s in [stride] + [1] * (num_blocks - 1):
                blocks.append(InvertedResidual(in_planes, out_planes, expansion, s))
                in_planes = out_planes
        self.layers = nn.Sequential(*blocks)
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        self.linear = nn.Linear(1280, num_classes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = F.relu(self.bn2(self.conv2(out)))
        out = F.avg_pool2d(out, 4).flatten(1)
        return self.linear(out)


# ======================================================================================
def get_model(name, num_classes=10):
    """Build a network from its name (same names as the official --net option)."""
    if name == 'ResNet18':
        return ResNet((2, 2, 2, 2), base_width=64, num_classes=num_classes)
    if name.startswith('ResNet18-'):                 # thin/wide variants, e.g. ResNet18-16 (Fig. 12)
        return ResNet((2, 2, 2, 2), base_width=int(name.split('-')[1]), num_classes=num_classes)
    if name == 'ResNet34':
        return ResNet((3, 4, 6, 3), base_width=64, num_classes=num_classes)
    if name == 'ConvNet64':                          # the paper's "6-layer ConvNet" (Table 2)
        return convnet(width=64, num_classes=num_classes)
    if name == 'ConvNet':                            # official name for the width-32 version
        return convnet(width=32, num_classes=num_classes)
    if name == 'VGG11':
        return VGG11(num_classes=num_classes)
    if name == 'MobileNetV2':
        return MobileNetV2(num_classes=num_classes)
    raise ValueError(f'Unknown architecture {name}')


def default_lr(name):
    """0.1 for ResNets, 0.01 for 'brittle' nets (forest/victims/optimization_strategy.py)."""
    lr = TRAIN_DEFAULTS['lr']
    if any(b in name.lower() for b in BRITTLE_NETS):
        lr *= 0.1
    return lr


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
