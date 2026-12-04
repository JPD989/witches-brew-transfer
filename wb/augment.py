"""Differentiable data augmentation (paper Section 3.4).

Re-implementation of `RandomTransform` from forest/data/diff_data_augmentation.py.
It is used in TWO places, exactly like in the official code:
  1. while brewing: every poison gets a random shift + flip at every step, and we backpropagate
     through the bilinear resampling (this is the "differentiable data augmentation" trick);
  2. while training the victim: the official code also augments every training batch with this
     same module (instead of torchvision's RandomCrop / RandomHorizontalFlip).

What the transform does, for CIFAR-10 (32x32, shift=8):
  * a random translation of up to +-4 pixels in x and y (continuous, not integer!),
    filled with zeros outside the image (zeros in *normalised* space = the mean colour),
  * a horizontal flip with probability 1/2,
  * bilinear resampling with F.grid_sample(align_corners=True).

Why "up to 4 pixels": with align_corners=True, the grid spans [-1, 1] over 32 pixel centres,
so one pixel is 2/31 grid units. The maximal shift is linspace(0,1,32)[8] = 8/31 grid units,
i.e. (8/31) / (2/31) = 4 pixels.
"""

import torch
import torch.nn.functional as F


class RandomTransform(torch.nn.Module):
    def __init__(self, image_size=32, shift=8, fliplr=True, mode='bilinear'):
        super().__init__()
        self.image_size = image_size
        self.max_shift = float(torch.linspace(0, 1, image_size)[shift])   # in grid units
        self.fliplr = fliplr
        self.mode = mode
        # identity sampling grid of shape (1, H, W, 2) with coordinates in [-1, 1]
        coords = torch.linspace(-1, 1, image_size)
        grid_x = coords.view(1, -1).repeat(image_size, 1)     # varies along the width
        grid_y = grid_x.t()                                   # varies along the height
        self.register_buffer('identity_grid', torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0),
                             persistent=False)

    def forward(self, x, randgen=None):
        """Augment a batch x of shape (B, 3, H, W). Each image gets its own random transform.

        randgen : optional (B, 4) tensor of uniform numbers in [0,1) (only used by tests to
                  compare against the official implementation with the same randomness).
        """
        batch_size = x.shape[0]
        if randgen is None:
            randgen = torch.rand(batch_size, 4, device=x.device, dtype=x.dtype)
        grid = self.identity_grid.to(device=x.device, dtype=x.dtype).repeat(batch_size, 1, 1, 1)

        shift_x = (randgen[:, 0] - 0.5) * 2 * self.max_shift
        shift_y = (randgen[:, 1] - 0.5) * 2 * self.max_shift
        grid[..., 0] = grid[..., 0] + shift_x.view(-1, 1, 1)
        grid[..., 1] = grid[..., 1] + shift_y.view(-1, 1, 1)

        if self.fliplr:
            flip = randgen[:, 2] > 0.5
            grid[flip, :, :, 0] = -grid[flip, :, :, 0]

        return F.grid_sample(x, grid, mode=self.mode, align_corners=True)
