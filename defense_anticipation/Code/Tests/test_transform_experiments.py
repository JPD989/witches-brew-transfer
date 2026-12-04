"""Small synthetic integration tests. No CIFAR download or full experiment.

python -B -m unittest tests.test_transform_experiments
EA_TEST_MPS=1 python -B -m unittest tests.test_transform_experiments.MPSTests
"""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

import experiment_pipeline as pipeline
from experiment_transforms import FixedColorJitter, JPEG, Resize, make_transform
from forest.victims.models import get_model
from forest.witchcoven.witch_base import _Witch


class TinyDataset(Dataset):
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    data_mean = [0.4914672374725342, 0.4822617471218109, 0.4467701315879822]
    data_std = [0.24703224003314972, 0.24348513782024384, 0.26158785820007324]

    def __init__(self, count, seed):
        pixels = torch.rand(count, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
        self.images = (pixels - torch.tensor(self.data_mean).view(1, 3, 1, 1)) / torch.tensor(self.data_std).view(1, 3, 1, 1)
        self.targets = [index % 10 for index in range(count)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index], index

    def get_target(self, index):
        return self.targets[index], index


def tiny_data(*args, **kwargs):
    return TinyDataset(40, 5), TinyDataset(20, 6)


def tiny_args():
    return pipeline.forest_arguments(epochs=2, attackiter=5, pbatch=4)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TransformTests(unittest.TestCase):
    def test_codec_forward_is_real_pillow_and_backward_is_nonzero(self):
        pixels = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(9))
        jpeg = JPEG(75)
        actual = jpeg.exact(pixels, ids=[0, 1], split="train")
        array = (pixels[0] * 255).round().byte().permute(1, 2, 0).numpy()
        with io.BytesIO() as stream:
            Image.fromarray(array).save(stream, format="JPEG", quality=75, subsampling=2, optimize=False)
            stream.seek(0)
            with Image.open(stream) as image:
                expected = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255
        self.assertTrue(torch.equal(actual[0], expected))
        pixels.requires_grad_()
        brewing = jpeg.brew(pixels, ids=[0, 1], split="train")
        self.assertTrue(torch.equal(brewing.detach(), actual))
        gradient = torch.autograd.grad(brewing.square().mean(), pixels)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0)

    def test_jitter_is_per_image_stable_across_batching_and_order(self):
        pixels = torch.rand(2, 3, 32, 32)
        c = FixedColorJitter()
        together = c.exact(pixels, ids=[4, 7], split="train")
        singles = torch.cat([c.exact(pixels[i:i + 1], ids=[key], split="train") for i, key in enumerate([4, 7])])
        self.assertTrue(torch.equal(together, singles))
        self.assertTrue(torch.equal(together, c.exact(pixels.flip(0), ids=[7, 4], split="train").flip(0)))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self.temporary = tempfile.TemporaryDirectory(prefix="ea-pipeline-test-")
        self.root = Path(self.temporary.name)
        self.datasets_patch = patch.object(pipeline.kettle_module, "construct_datasets", tiny_data)
        self.datasets_patch.start()

    def tearDown(self):
        self.datasets_patch.stop()
        self.temporary.cleanup()

    def runner(self, name="run", device="cpu"):
        return pipeline.ExperimentRunner(self.root / name, args=tiny_args(), device=device, brew_save_every=1)

    def test_complete_matrix_and_target_transform_semantics(self):
        captures = []
        original = _Witch._initialize_brew
        def capture(witch, victim, kettle):
            original(witch, victim, kettle)
            captures.append(witch.targets.detach().cpu().clone())
        with patch.object(_Witch, "_initialize_brew", capture), quiet():
            runner = self.runner()
            runner.run_transform("2000000000", Resize(24), [1917998540])
        rows = json.loads((runner.root / "results.json").read_text())["rows"]
        self.assertEqual(len(rows), 16)
        self.assertEqual({row["poison_method"] for row in rows}, {"control", *pipeline.METHODS})
        self.assertTrue(all(row["control_target_correct"] is not None for row in rows))
        for row in rows:
            self.assertAlmostEqual(row["poison_confidence"], np.exp(-row["target_adversarial_loss"]), places=6)
        context = runner.context
        target = torch.stack([x[0] for x in context["data"].targetset])
        self.assertTrue(torch.equal(captures[0], target))
        self.assertTrue(torch.equal(captures[1], target))
        dm, ds = context["data"].dm, context["data"].ds
        ids = context["selection"]["target_ids"]
        expected = (Resize(24).exact(target * ds + dm, ids=ids, split="test") - dm) / ds
        torch.testing.assert_close(captures[2], expected, atol=0, rtol=0)
        hashes = {str(p): file_hash(p) for p in (runner.root / "models").glob("*.pt")}
        hashes.update({str(p): file_hash(p) for p in (runner.root / "poisons").glob("*.pt")})
        with quiet():
            runner.run_transform("2000000000", Resize(24), [1917998540])
        self.assertTrue(all(file_hash(Path(path)) == value for path, value in hashes.items()))
        self.assertEqual(len(json.loads((runner.root / "results.json").read_text())["rows"]), 16)

    def test_nonlinear_C_is_applied_to_whole_poisoned_image(self):
        with quiet():
            runner = self.runner()
            context = runner.prepare_case("2000000000")
            delta = context["data"].initialize_poison()
            prepared = runner.training_data(context, JPEG(50), delta)
        c = JPEG(50)
        dm, ds = context["data"].dm, context["data"].ds
        image_id = context["selection"]["poison_ids"][0]
        x = context["data"].trainset[image_id][0][None]
        expected = (c.exact((x + delta[:1]) * ds + dm, ids=[image_id], split="train") - dm) / ds
        self.assertTrue(torch.equal(prepared.trainset[image_id][0], expected[0]))
        clean_id = next(i for i in range(40) if i not in context["selection"]["poison_ids"])
        clean = context["data"].trainset[clean_id][0][None]
        expected_clean = (c.exact(clean * ds + dm, ids=[clean_id], split="train") - dm) / ds
        self.assertTrue(torch.equal(prepared.trainset[clean_id][0], expected_clean[0]))

    def test_brew_mid_iteration_checkpoint_resume_matches_uninterrupted(self):
        runner = self.runner("resumed")
        original_save = pipeline.atomic_save
        interrupted = False
        def interrupt(payload, path):
            nonlocal interrupted
            original_save(payload, path)
            if (not interrupted and payload["manifest"].get("kind") == "poison"
                    and payload.get("next_step") == 2):
                interrupted = True
                raise pipeline.TimeBudgetReached("simulated interruption")
        with patch.object(pipeline, "atomic_save", interrupt), quiet():
            with self.assertRaises(pipeline.TimeBudgetReached):
                runner.run_transform("2000000000", Resize(24), [1917998540])
        with quiet():
            # Recreate the runner, as happens when the user restarts the process.
            runner = self.runner("resumed")
            runner.run_transform("2000000000", Resize(24), [1917998540])
            reference = self.runner("continuous")
            reference.run_transform("2000000000", Resize(24), [1917998540])
        for path in (runner.root / "poisons").glob("*.pt"):
            a = torch.load(path, weights_only=False)
            b = torch.load(reference.root / "poisons" / path.name, weights_only=False)
            self.assertTrue(torch.equal(a["delta"], b["delta"]))
        for path in (runner.root / "models").glob("*.pt"):
            a = torch.load(path, weights_only=False)
            b = torch.load(reference.root / "models" / path.name, weights_only=False)
            self.assertTrue(all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"]))

    def test_victim_epoch_resume_matches_uninterrupted(self):
        original_save = pipeline.atomic_save
        interrupted = False
        def interrupt(payload, path):
            nonlocal interrupted
            original_save(payload, path)
            if (not interrupted and payload["manifest"].get("kind") == "victim"
                    and payload.get("next_epoch") == 1):
                interrupted = True
                raise pipeline.TimeBudgetReached("simulated interruption")
        with patch.object(pipeline, "atomic_save", interrupt), quiet():
            with self.assertRaises(pipeline.TimeBudgetReached):
                self.runner("resumed").run_transform("2000000000", Resize(24), [1917998540])
        with quiet():
            resumed = self.runner("resumed")
            resumed.run_transform("2000000000", Resize(24), [1917998540])
            reference = self.runner("continuous")
            reference.run_transform("2000000000", Resize(24), [1917998540])
        for path in (resumed.root / "models").glob("*.pt"):
            a = torch.load(path, weights_only=False)
            b = torch.load(reference.root / "models" / path.name, weights_only=False)
            self.assertTrue(all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"]))

    def test_existing_pilot_reuse_and_ordinary_brew_parity(self):
        import pilot_baseline
        import pilot_resize
        import pilot_adaptive_resize
        legacy = self.root / "legacy"
        with quiet():
            pilot_baseline.run(tiny_args(), legacy / "baseline", torch.device("cpu"))
            pilot_resize.run(legacy / "baseline", legacy / "resize24", torch.device("cpu"))
            pilot_adaptive_resize.run(legacy / "baseline", legacy / "adaptive_resize24", torch.device("cpu"))
            pilot_adaptive_resize.run(legacy / "baseline", legacy / "adaptive_resize24_targetC", torch.device("cpu"),
                                      brewing_target="resized")
        hashes = {str(p): file_hash(p) for p in legacy.rglob("*") if p.is_file()}
        runner = pipeline.ExperimentRunner(self.root / "imported", args=tiny_args(), device="cpu", legacy_root=legacy)
        with quiet():
            runner.run_transform("2000000000", Resize(24), [1917998540])
        rows = json.loads((runner.root / "results.json").read_text())["rows"]
        self.assertEqual(sum(row["imported_model"] for row in rows), 14)
        self.assertTrue(all(file_hash(Path(path)) == value for path, value in hashes.items()))
        # With the very same clean snapshot/RNG, the new brewing loop must
        # reproduce the old ordinary brew when there is no transform.
        parity = pipeline.ExperimentRunner(self.root / "parity", args=tiny_args(), device="cpu", legacy_root=legacy)
        with quiet():
            context = parity.prepare_case("2000000000")
            path, saved = parity.surrogate(context)
            with patch.object(parity, "legacy_poison", return_value=(None, None)):
                _, brewed = parity.poison(context, Resize(24), "ordinary", path, saved)
        old = torch.load(legacy / "baseline/poison.pt", weights_only=False)
        self.assertTrue(torch.equal(old["delta"], brewed["delta"]))

    def test_two_cases_share_controls_but_keep_target_evaluations_distinct(self):
        runner = self.runner()
        with quiet():
            runner.run_transform("2000000000", Resize(24), [1917998540])
            runner.run_transform("2100000000", Resize(24), [1917998540])
        rows = json.loads((runner.root / "results.json").read_text())["rows"]
        self.assertEqual(len(rows), 32)
        for transformed in (False, True):
            controls = [row for row in rows if row["poison_method"] == "control" and row["training_C"] == transformed]
            self.assertEqual(len({row["model_path"] for row in controls}), 1)
            self.assertEqual(len({row["case_key"] for row in controls}), 2)

    def test_settings_cannot_be_mixed_in_the_same_output(self):
        self.runner()
        changed = tiny_args()
        changed.epochs = 3
        with self.assertRaises(ValueError):
            pipeline.ExperimentRunner(self.root / "run", args=changed, device="cpu")


@unittest.skipUnless(os.environ.get("EA_TEST_MPS") == "1", "MPS tests explicitly enabled on the host")
class MPSTests(PipelineTests):
    # Inherit dataset setup, but run only the GPU-specific tests below.
    test_complete_matrix_and_target_transform_semantics = None
    test_nonlinear_C_is_applied_to_whole_poisoned_image = None
    test_brew_mid_iteration_checkpoint_resume_matches_uninterrupted = None
    test_victim_epoch_resume_matches_uninterrupted = None
    test_existing_pilot_reuse_and_ordinary_brew_parity = None
    test_two_cases_share_controls_but_keep_target_evaluations_distinct = None
    test_settings_cannot_be_mixed_in_the_same_output = None

    def test_full_matrices_on_gpu(self):
        self.assertTrue(torch.backends.mps.is_available())
        for spec in ("resize:24", "jpeg:75", "jitter:0.2"):
            with self.subTest(transform=spec), quiet():
                runner = self.runner(spec.replace(":", "-"), "mps")
                runner.run_transform("2000000000", make_transform(spec), [1917998540])
                rows = json.loads((runner.root / "results.json").read_text())["rows"]
                self.assertEqual(len(rows), 16)
                self.assertTrue(all(np.isfinite(row["target_adversarial_loss"]) for row in rows))

    def test_mixed_gradients_agree_with_cpu(self):
        torch.manual_seed(17)
        base = get_model("ResNet18-16", "CIFAR10").eval()
        pixels = torch.randint(40, 210, (2, 3, 32, 32)).float() / 255
        target = torch.randint(40, 210, (1, 3, 32, 32)).float() / 255
        for spec in ("resize:24", "jpeg:75", "jitter:0.2"):
            gradients = []
            for name in ("cpu", "mps"):
                import copy
                model = copy.deepcopy(base).to(name)
                c = make_transform(spec)
                x = pixels.to(name).requires_grad_()
                y = torch.tensor([6, 6], device=name)
                mean = torch.tensor(TinyDataset.data_mean, device=name).view(1, 3, 1, 1)
                std = torch.tensor(TinyDataset.data_std, device=name).view(1, 3, 1, 1)
                xt = c.exact(target.to(name), ids=[8745], split="test")
                target_grad = tuple(g.detach() for g in torch.autograd.grad(
                    torch.nn.functional.cross_entropy(model((xt - mean) / std), y[:1]), model.parameters()))
                gp = torch.autograd.grad(torch.nn.functional.cross_entropy(
                    model((c.brew(x, ids=[1, 2], split="train") - mean) / std), y), model.parameters(), create_graph=True)
                a = torch.cat([g.flatten() for g in gp])
                b = torch.cat([g.flatten() for g in target_grad])
                loss = 1 - torch.nn.functional.cosine_similarity(a, b, dim=0)
                gradients.append(torch.autograd.grad(loss, x)[0].cpu())
            relative = (gradients[0] - gradients[1]).norm() / gradients[0].norm()
            self.assertLess(float(relative), 0.002, f"{spec}: CPU/MPS relative error {relative}")


if __name__ == "__main__":
    unittest.main()
