import tempfile
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

from scripts.segment_3d_medical import (
    _compute_volumes,
    _discover_modalities,
    _make_preview,
    _sanitize_case_id,
)


matplotlib.use("Agg")


def test_sanitize_case_id():
    assert _sanitize_case_id("BraTS Case#01") == "BraTS_Case_01"


def test_discover_modalities_by_suffix():
    td = Path(tempfile.mkdtemp())
    arr = np.zeros((8, 8, 8), dtype=np.float32)
    for i in range(4):
        nib.save(nib.Nifti1Image(arr, np.eye(4)), td / f"x_{i:04d}.nii.gz")
    mods = _discover_modalities(td)
    assert len(mods) == 4
    assert mods[0].name.endswith("_0000.nii.gz")


def test_volume_and_preview_generation():
    td = Path(tempfile.mkdtemp())
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[2:5, 2:5, 2:5] = 1
    seg[5:7, 5:7, 5:7] = 4
    flair = np.random.rand(10, 10, 10).astype(np.float32)

    seg_p = td / "seg.nii.gz"
    flair_p = td / "flair.nii.gz"
    nib.save(nib.Nifti1Image(seg, np.eye(4)), seg_p)
    nib.save(nib.Nifti1Image(flair, np.eye(4)), flair_p)

    rep = _compute_volumes(seg_p)
    assert rep["volumes_ml"]["WT"] > 0
    assert rep["volumes_ml"]["ET"] > 0

    out_png = td / "preview.png"
    _make_preview(flair_p, seg_p, out_png)
    assert out_png.exists()
