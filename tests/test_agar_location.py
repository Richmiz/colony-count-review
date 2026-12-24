import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from PIL import Image
except ImportError as exc:
    raise unittest.SkipTest("Location tests require PyTorch and Pillow") from exc

import agar_location as loc


class LocationTests(unittest.TestCase):
    def test_padded_centers_collisions_and_empty(self):
        image = Image.new("RGB", (200, 100))
        target, valid = loc.target_map((image.size, [(0, 0), (1, 1), (199, 99)]), image)
        self.assertTrue(valid)
        self.assertEqual(target[20, 0], 2)
        self.assertEqual(target[59, 79], 1)
        self.assertEqual(target.sum(), 3)
        empty, valid = loc.target_map((image.size, []), image)
        self.assertTrue(valid)
        self.assertEqual(empty.sum(), 0)
        with self.assertRaises(ValueError):
            loc.target_map(((1, 1), []), image)
        image.getexif()[274] = 6
        with self.assertRaises(ValueError):
            loc.target_map((image.size, []), image)

    def test_labels_and_split(self):
        rows = [dict(role="agar_train", filename="1.jpg", reference_count="1")]
        box = dict(id=1, image_id=1, category_id=2, bbox=[2, 4, 2, 2])
        coco = dict(images=[dict(id=1, file_name="1.jpg", width=10, height=10)],
                    categories=[dict(id=2, supercategory="microbes"), dict(id=3, supercategory="other")],
                    annotations=[box, dict(box, id=2, category_id=3)])
        self.assertEqual(loc.index_points(rows, coco)["1.jpg"][1], [(3, 5)])
        box["bbox"][0] = 20
        self.assertIsNone(loc.index_points(rows, coco)["1.jpg"][1])
        with self.assertRaises(ValueError):
            loc.index_points([dict(rows[0], role="agar_calibration")], coco)
        with self.assertRaises(ValueError):
            loc.index_points([dict(rows[0], reference_count=2)], coco)
        with self.assertRaises(ValueError):
            loc.training_points(rows, b"changed")

    def test_count_only_loss(self):
        rates = torch.tensor([[[1., 2.]], [[1., 2.]]], requires_grad=True)
        target = torch.tensor([[[0., 2.]], [[0., 0.]]])
        loss = loc.objective(rates, target, torch.tensor([True, False]), torch.tensor([2., 2.]))
        loss.backward()
        self.assertTrue(torch.allclose(rates.grad[0], torch.tensor([[0.5, 0.]])))
        self.assertEqual(rates.grad[1, 0, 0], rates.grad[1, 0, 1])

    def test_cpu_step_and_checkpoint(self):
        torch.set_num_threads(2)
        model = loc.LocationCounter()
        optimizer = torch.optim.AdamW(model.parameters())
        x = torch.randn(2, 3, loc.SIDE, loc.SIDE)
        y = torch.zeros(2, 80, 80)
        y[1, 40, 40] = 2
        batch = torch.utils.data.TensorDataset(x, torch.tensor([0., 2.]), torch.arange(2),
                                               y, torch.tensor([True, True]))
        loc.train_epoch(model, optimizer, torch.utils.data.DataLoader(batch, 2), lambda z: z)
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x).expm1(), model.rates(x).sum((1, 2))))
            saved = io.BytesIO()
            torch.save(model.state_dict(), saved)
            saved.seek(0)
            restored = loc.LocationCounter().eval()
            restored.load_state_dict(torch.load(saved, weights_only=True))
            self.assertTrue(torch.equal(restored(x), model(x)))
