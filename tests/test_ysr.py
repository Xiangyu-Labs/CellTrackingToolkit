from __future__ import annotations

import unittest

import numpy as np

from celltrack import ysr


def _instances(masks: list[np.ndarray], scores: list[float]) -> ysr.Instances:
    stack = np.stack(masks)
    boxes = []
    for mask in stack:
        ys, xs = np.nonzero(mask)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return ysr.Instances(np.asarray(boxes, np.float32), stack, np.asarray(scores, np.float32))


class ViewTests(unittest.TestCase):
    def test_every_view_maps_back_to_the_original_image(self):
        mask = np.zeros((6, 9), bool)
        mask[1:3, 2:7] = True
        original = _instances([mask], [0.9])
        for ops in ysr.REFEREE_VIEWS:
            seen = ysr._forward(mask, ops)
            back = ysr._undo(_instances([seen], [0.9]), ops)
            np.testing.assert_array_equal(back.masks[0], mask, err_msg=ops)
            np.testing.assert_allclose(back.boxes[0], original.boxes[0], err_msg=ops)

    def test_matching_cells_from_views_are_fused_and_averaged(self):
        a = np.zeros((16, 16), bool)
        a[0:8, 0:8] = True
        b = np.zeros((16, 16), bool)
        b[8:16, 8:16] = True
        first = _instances([a, b], [0.8, 0.6])
        second = _instances([a], [0.4])
        fused = ysr._merge_views([first, second], 0.5, 300, "cpu")
        self.assertEqual(len(fused), 2)
        np.testing.assert_allclose(sorted(fused.scores), [0.3, 0.6])


class OutlineTests(unittest.TestCase):
    def test_each_cell_becomes_one_normalised_polygon(self):
        mask = np.zeros((10, 20), bool)
        mask[2:8, 5:15] = True
        lines = ysr.polygon_lines(_instances([mask], [0.9]))
        self.assertEqual(len(lines), 1)
        values = [float(value) for value in lines[0].split()]
        self.assertEqual(values[0], 0)
        xy = np.asarray(values[1:]).reshape(-1, 2)
        self.assertTrue(((xy >= 0) & (xy <= 1)).all())

    def test_no_cells_give_no_lines(self):
        empty = ysr.Instances(np.zeros((0, 4), np.float32), np.zeros((0, 4, 4), bool), np.zeros(0, np.float32))
        self.assertEqual(ysr.polygon_lines(empty), [])


if __name__ == "__main__":
    unittest.main()
