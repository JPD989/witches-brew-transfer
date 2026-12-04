"""Image-space C operators for experiment_pipeline.py.

Contract: deterministic, per-image RGB float NCHW [0,1] -> same shape/range.
`ids` are original dataset IDs; `split` distinguishes train and test images.
For nondifferentiable C, supply a differentiable proxy. Brewing uses EXACT
forward values and the proxy's backward rule; victim training/evaluation use C.
"""

import hashlib
import importlib.util
import io
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, features
import torch
import torch.nn.functional as F


TRANSFORM_VERSION = 1


class ImageTransform:
    approximate_backward = False

    def describe(self):
        raise NotImplementedError

    def exact(self, pixels, *, ids, split):
        raise NotImplementedError

    def proxy(self, pixels, *, ids, split):
        return self.exact(pixels, ids=ids, split=split)

    def brew(self, pixels, *, ids, split):
        if not self.approximate_backward:
            return self.exact(pixels, ids=ids, split=split)
        exact = self.exact(pixels.detach(), ids=ids, split=split)
        proxy = self.proxy(pixels, ids=ids, split=split)
        return exact.detach() + (proxy - proxy.detach())


class Identity(ImageTransform):
    def describe(self):
        return dict(kind="identity", version=TRANSFORM_VERSION)

    def exact(self, pixels, *, ids, split):
        return pixels


class Resize(ImageTransform):
    def __init__(self, size=24):
        self.size = int(size)
        if not 1 <= self.size <= 32:
            raise ValueError("Resize size must be between 1 and 32.")

    def describe(self):
        return dict(kind="resize", size=self.size, mode="bilinear", antialias=True,
                    align_corners=False, version=TRANSFORM_VERSION)

    def exact(self, pixels, *, ids, split):
        shape = pixels.shape[-2:]
        small = F.interpolate(pixels, size=(self.size, self.size), mode="bilinear",
                              align_corners=False, antialias=True)
        return F.interpolate(small, size=shape, mode="bilinear",
                             align_corners=False, antialias=True)


class FixedColorJitter(ImageTransform):
    """Independent, seeded brightness/contrast/saturation factors for each image.

    This represents one collection-stage alteration, not random augmentation
    resampled each epoch. Order is fixed: brightness, contrast, saturation.
    """

    def __init__(self, strength=0.2, seed=731):
        self.strength, self.seed = float(strength), int(seed)
        self._factors = {}
        if not 0 <= self.strength < 1:
            raise ValueError("Jitter strength must be in [0,1).")

    def describe(self):
        return dict(kind="color_jitter", strength=self.strength, seed=self.seed,
                    sampling="fixed-per-image", order="brightness-contrast-saturation",
                    hue=0, version=TRANSFORM_VERSION)

    def factors(self, ids, split, device, dtype):
        result = []
        for image_id in ids:
            key = (split, int(image_id))
            if key not in self._factors:
                digest = hashlib.sha256(f"{self.seed}/{split}/{int(image_id)}".encode()).digest()
                numbers = np.frombuffer(digest[:24], dtype="<u8").astype(np.float64) / (2.0 ** 64)
                self._factors[key] = (1 - self.strength + 2 * self.strength * numbers).tolist()
            result.append(self._factors[key])
        return torch.tensor(result, device=device, dtype=dtype).view(-1, 3, 1, 1, 1)

    def exact(self, pixels, *, ids, split):
        factors = self.factors(ids, split, pixels.device, pixels.dtype)
        weights = pixels.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
        result = (pixels * factors[:, 0]).clamp(0, 1)
        grey_mean = (result * weights).sum(1, keepdim=True).mean((-2, -1), keepdim=True)
        result = (factors[:, 1] * result + (1 - factors[:, 1]) * grey_mean).clamp(0, 1)
        grey = (result * weights).sum(1, keepdim=True)
        return (factors[:, 2] * result + (1 - factors[:, 2]) * grey).clamp(0, 1)


class GaussianBlur(ImageTransform):
    def __init__(self, sigma=0.6):
        self.sigma = float(sigma)
        if self.sigma <= 0:
            raise ValueError("Blur sigma must be positive.")

    def describe(self):
        return dict(kind="gaussian", sigma=self.sigma, padding="reflect", version=TRANSFORM_VERSION)

    def exact(self, pixels, *, ids, split):
        radius = min(int(math.ceil(3 * self.sigma)), min(pixels.shape[-2:]) - 1)
        coordinates = torch.arange(-radius, radius + 1, device=pixels.device, dtype=pixels.dtype)
        weights = torch.exp(-coordinates.square() / (2 * self.sigma ** 2))
        weights = weights / weights.sum()
        kernel = (weights[:, None] * weights[None, :])[None, None].repeat(3, 1, 1, 1)
        return F.conv2d(F.pad(pixels, (radius,) * 4, mode="reflect"), kernel, groups=3)


class JPEG(ImageTransform):
    """Pillow/libjpeg forward; DCT-based cubic or STE rounding proxy backward.

    This is a BPDA estimator, not an exact derivative of the discrete codec.
    No claim is made that the proxy is the official Reich et al. implementation.
    """

    approximate_backward = True

    def __init__(self, quality=75, backward="cubic", subsampling=2):
        self.quality, self.backward, self.subsampling = int(quality), backward, int(subsampling)
        if not 1 <= self.quality <= 95:
            raise ValueError("JPEG quality must be between 1 and 95.")
        if backward not in ("cubic", "ste") or self.subsampling not in (0, 2):
            raise ValueError("Use JPEG backward cubic/ste and subsampling 0/2.")
        stream = io.BytesIO()
        Image.new("RGB", (32, 32)).save(stream, format="JPEG", quality=self.quality,
                                       subsampling=self.subsampling)
        stream.seek(0)
        with Image.open(stream) as image:
            self.qtables = [image.quantization[0], image.quantization[1]]
        self._constants = {}

    def describe(self):
        return dict(kind="jpeg", quality=self.quality, subsampling=self.subsampling,
                    encoder="Pillow/libjpeg", libjpeg=features.version_codec("jpg"),
                    backward=f"exact-forward-bpda-dct-{self.backward}",
                    chroma_proxy="box-down-bilinear-up", version=TRANSFORM_VERSION)

    def exact(self, pixels, *, ids, split):
        arrays = (pixels.detach().clamp(0, 1) * 255).round().to(torch.uint8)
        arrays = arrays.permute(0, 2, 3, 1).cpu().numpy()
        decoded = []
        for array in arrays:
            with io.BytesIO() as stream:
                Image.fromarray(array).save(stream, format="JPEG", quality=self.quality,
                                            subsampling=self.subsampling, optimize=False)
                stream.seek(0)
                with Image.open(stream) as image:
                    decoded.append(torch.from_numpy(np.array(image.convert("RGB"), copy=True)))
        return torch.stack(decoded).permute(0, 3, 1, 2).to(pixels.device, pixels.dtype) / 255

    def _round(self, x):
        rounded = x.round().detach()
        if self.backward == "cubic":
            return rounded + (x - rounded).pow(3)
        return x + (rounded - x).detach()

    def _plane(self, plane, table):
        key = (str(plane.device), str(plane.dtype))
        if key not in self._constants:
            n = torch.arange(8, device=plane.device, dtype=plane.dtype)
            dct = torch.cos(math.pi / 16 * n[:, None] * (2 * n[None, :] + 1)) * 0.5
            dct[0] /= math.sqrt(2)
            tables = torch.tensor(self.qtables, device=plane.device, dtype=plane.dtype).reshape(2, 8, 8)
            self._constants[key] = (dct, tables)
        dct, tables = self._constants[key]
        batch, height, width = plane.shape
        if height % 8 or width % 8:
            raise ValueError("The JPEG brewing proxy requires dimensions divisible by 8 (and 16 for 4:2:0).")
        blocks = plane.reshape(batch, height // 8, 8, width // 8, 8).permute(0, 1, 3, 2, 4)
        frequency = dct @ (blocks - 128) @ dct.T
        restored = dct.T @ (self._round(frequency / tables[table]) * tables[table]) @ dct + 128
        return restored.permute(0, 1, 3, 2, 4).reshape(batch, height, width)

    def proxy(self, pixels, *, ids, split):
        rgb = pixels.clamp(0, 1) * 255
        r, g, b = rgb.unbind(1)
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
        y = self._plane(y, 0)
        if self.subsampling == 2:
            chroma = F.avg_pool2d(torch.stack([cb, cr], 1), 2)
            cb, cr = chroma.unbind(1)
        cb, cr = self._plane(cb, 1), self._plane(cr, 1)
        if self.subsampling == 2:
            chroma = F.interpolate(torch.stack([cb, cr], 1), size=y.shape[-2:],
                                   mode="bilinear", align_corners=False)
            cb, cr = chroma.unbind(1)
        cb, cr = cb - 128, cr - 128
        return torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr,
                            y + 1.772 * cb], 1).div(255).clamp(0, 1)


def make_transform(spec, seed=731, plugin_config=None):
    kind, _, value = spec.partition(":")
    if kind == "identity":
        return Identity()
    if kind == "resize":
        return Resize(int(value or 24))
    if kind == "jpeg":
        return JPEG(int(value or 75))
    if kind == "jpeg-ste":
        return JPEG(int(value or 75), backward="ste")
    if kind in ("jitter", "color-jitter"):
        return FixedColorJitter(float(value or 0.2), seed)
    if kind == "gaussian":
        return GaussianBlur(float(value or 0.6))
    if kind == "custom":
        filename, factory = value.rsplit(":", 1)
        path = Path(filename).expanduser().resolve()
        name = "_experiment_custom_" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        transform = getattr(module, factory)(**(plugin_config or {}))
        if not isinstance(transform, ImageTransform):
            raise TypeError("Custom factories must return an ImageTransform subclass.")
        transform.plugin_source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        return transform
    raise ValueError("Choose resize:24, jpeg:75, jpeg-ste:75, jitter:0.2, gaussian:0.6, or custom:FILE:FACTORY.")


def transform_description(transform):
    description = dict(transform.describe())
    if hasattr(transform, "plugin_source_sha256"):
        description["plugin_source_sha256"] = transform.plugin_source_sha256
    return description
