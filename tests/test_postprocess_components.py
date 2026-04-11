from pathlib import Path

from scripts.inference.segment_3d_medical import _compute_volumes


def test_compute_volumes_supports_et_label_3(tmp_path: Path):
    import nibabel as nib
    import numpy as np

    arr = np.zeros((6, 6, 6), dtype=np.int16)
    arr[1:3, 1:3, 1:3] = 1
    arr[3:5, 3:5, 3:5] = 2
    arr[2:4, 2:4, 2:4] = 3
    p = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(p))

    out = _compute_volumes(p)
    assert out["label_mapping"]["ET"] == 3
    assert out["volumes_ml"]["ET"] > 0.0
