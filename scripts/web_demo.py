import json
from pathlib import Path
import sys

import streamlit as st
import torch

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.inference.segment_3d_medical import build_parser, run_inference


def _run_case(
    case_dir: str,
    output_dir: str,
    model_folder: str,
    folds: str,
    checkpoint: str,
    device: str,
    tile_step_size: float,
    disable_tta: bool,
    min_component_voxels: int,
    keep_largest_per_label: bool,
) -> Path:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--case-dir",
            case_dir,
            "--output-dir",
            output_dir,
            "--model-folder",
            model_folder,
            "--folds",
            folds,
            "--checkpoint",
            checkpoint,
            "--device",
            device,
            "--tile-step-size",
            str(tile_step_size),
            "--num-processes-preprocessing",
            "1",
            "--num-processes-export",
            "1",
            "--overwrite",
        ]
    )
    if disable_tta:
        args.disable_tta = True
    args.postprocess_min_component_voxels = int(min_component_voxels)
    args.postprocess_keep_largest_per_label = bool(keep_largest_per_label)
    run_inference(args)
    return Path(output_dir) / "run_summary.json"


def main() -> None:
    st.set_page_config(page_title="Brain Tumor Segmentation Demo", layout="wide")
    st.title("Brain Tumor Segmentation Demo")
    st.caption("nnUNetv2 BraTS inference with optional connected-component postprocessing")

    default_model = str(
        Path("nnUNet_results") / "Dataset001_BraTS" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    )
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    col1, col2 = st.columns(2)
    with col1:
        case_dir = st.text_input("Case directory (contains 4 modalities)", value=r"D:\cases\case_001")
        output_dir = st.text_input("Output directory", value=r"D:\brain-tumor-segmentation\outputs\web_demo")
        model_folder = st.text_input("Model folder", value=default_model)
        folds = st.text_input("Folds", value="0,1,2,3,4")
        checkpoint = st.selectbox("Checkpoint", ["checkpoint_final.pth", "checkpoint_best.pth", "checkpoint_latest.pth"])
    with col2:
        device = st.selectbox("Device", [default_device, "cpu", "cuda"])
        tile_step_size = st.slider("Tile step size", min_value=0.3, max_value=0.9, value=0.5, step=0.1)
        disable_tta = st.checkbox("Disable TTA (faster, less robust)", value=False)
        min_component_voxels = st.number_input(
            "Postprocess: min component voxels", min_value=0, max_value=20000, value=200, step=50
        )
        keep_largest_per_label = st.checkbox("Postprocess: keep largest component per label", value=False)

    run_btn = st.button("Run Segmentation", type="primary")
    if run_btn:
        with st.spinner("Running nnUNet inference..."):
            try:
                summary_path = _run_case(
                    case_dir=case_dir,
                    output_dir=output_dir,
                    model_folder=model_folder,
                    folds=folds,
                    checkpoint=checkpoint,
                    device=device,
                    tile_step_size=tile_step_size,
                    disable_tta=disable_tta,
                    min_component_voxels=int(min_component_voxels),
                    keep_largest_per_label=keep_largest_per_label,
                )
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                return

        if not summary_path.exists():
            st.warning("Run completed but run_summary.json not found")
            return

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        st.success(f"Done: {len(summary.get('cases', []))} case(s)")

        for c in summary.get("cases", []):
            st.subheader(c.get("case_id", "case"))
            st.write(
                {
                    "WT_ml": c.get("WT_ml"),
                    "TC_ml": c.get("TC_ml"),
                    "ET_ml": c.get("ET_ml"),
                    "segmentation": c.get("segmentation"),
                    "report": c.get("report"),
                }
            )
            preview = Path(c.get("preview", ""))
            if preview.exists():
                st.image(str(preview), caption=preview.name, use_container_width=True)


if __name__ == "__main__":
    main()
