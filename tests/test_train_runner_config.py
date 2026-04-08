import importlib


def _load_runner():
    tr = importlib.import_module("scripts.train_nnunet_full")
    return importlib.reload(tr)


def test_parse_target_folds_from_range(monkeypatch):
    tr = _load_runner()
    monkeypatch.delenv("NNUNET_FOLDS", raising=False)
    monkeypatch.setenv("NNUNET_START_FOLD", "1")
    monkeypatch.setenv("NNUNET_END_FOLD", "3")
    folds = tr.parse_target_folds()
    assert folds == [1, 2, 3]


def test_parse_target_folds_from_explicit(monkeypatch):
    tr = _load_runner()
    monkeypatch.setenv("NNUNET_FOLDS", "1,3,4")
    folds = tr.parse_target_folds()
    assert folds == [1, 3, 4]


def test_dataset_ready_non_strict(monkeypatch, tmp_path):
    tr = _load_runner()
    ds_name = "DatasetXYZ"
    monkeypatch.setenv("NNUNET_DATASET_NAME", ds_name)
    monkeypatch.setenv("NNUNET_STRICT_DATASET_CHECK", "0")

    raw = tmp_path / "raw"
    pre = tmp_path / "pre"
    (raw / ds_name / "imagesTr").mkdir(parents=True)
    (raw / ds_name / "labelsTr").mkdir(parents=True)
    (pre / ds_name / "nnUNetPlans_3d_fullres").mkdir(parents=True)

    (raw / ds_name / "imagesTr" / "a_0000.nii.gz").write_text("x", encoding="utf-8")
    (raw / ds_name / "labelsTr" / "a.nii.gz").write_text("x", encoding="utf-8")
    (pre / ds_name / "nnUNetPlans_3d_fullres" / "a.pkl").write_text("x", encoding="utf-8")
    (pre / ds_name / "nnUNetPlans_3d_fullres" / "a_seg.b2nd").write_text("x", encoding="utf-8")

    monkeypatch.setattr(tr, "RAW", raw)
    monkeypatch.setattr(tr, "PRE", pre)
    monkeypatch.setattr(tr, "DATASET_NAME", ds_name)

    assert tr.dataset_ready() is True
