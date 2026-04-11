import numpy as np

from scripts.inference.segment_3d_medical import _postprocess_labels


def test_remove_small_components_only():
    seg = np.zeros((8, 8, 8), dtype=np.int16)
    seg[1:4, 1:4, 1:4] = 1
    seg[6, 6, 6] = 1

    out, stats = _postprocess_labels(seg, min_component_voxels=5, keep_largest_per_label=False)

    assert out[6, 6, 6] == 0
    assert int((out == 1).sum()) == 27
    assert stats["1"]["components_before"] == 2
    assert stats["1"]["components_after"] == 1
    assert stats["1"]["removed_voxels"] == 1


def test_keep_largest_component_per_label():
    seg = np.zeros((8, 8, 8), dtype=np.int16)
    seg[1:4, 1:4, 1:4] = 4
    seg[5:7, 5:7, 5:7] = 4

    out, stats = _postprocess_labels(seg, min_component_voxels=0, keep_largest_per_label=True)

    assert int((out == 4).sum()) == 27
    assert stats["4"]["components_before"] == 2
    assert stats["4"]["components_after"] == 1
    assert stats["4"]["removed_voxels"] == 8
