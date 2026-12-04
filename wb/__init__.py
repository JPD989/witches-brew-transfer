"""Reproduction of "Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching" (ICLR 2021) on CIFAR-10.

Modules
-------
config        constants of the paper and of the official code (recipes, Table 4 cases, reported numbers)
data          CIFAR-10 as normalised tensors on the GPU (+ a synthetic stand-in for smoke tests)
threat_model  sampling of a poisoning case from a poisonkey (identical to the official code)
augment       differentiable augmentation (random shift +-4 px, flip, bilinear resampling)
models        ResNet-18, ConvNet64, VGG11, MobileNetV2 for CIFAR-10
train         training recipe of the paper (clean surrogate and poisoned victims)
brew          the gradient-matching attack (Algorithm 1)
utils         seeding, logging, json, statistics
"""
