param(
  [int]$Fold = 0,
  [int]$Epochs = 40
)

$python = "D:\kk\conda\envs\brats\python.exe"
$repo = "D:\brain-tumor-segmentation"

& $python "scripts/train_2d_slice_baseline.py" --fold $Fold --epochs $Epochs --eval-every 2 --stability-window 5 --eval-cases 12 --max-train-cases 220 --max-val-cases 48 --items-per-case 8 --active-train-cases 32 --image-size 192 --base-filters 32 --batch-size 4 --num-workers 2 --lr 3e-4 --weight-decay 1e-4 --amp --device cuda --resume --hd95-stride 2 --max-eval-slices 96 --fg-prob 0.85 --cache-cases 6 --prefetch-factor 2 --grad-accum-steps 3 --focal-gamma 2.0 --w-wt 1.0 --w-tc 2.0 --w-et 3.0 --th-wt 0.45 --th-tc 0.35 --th-et 0.25 --min-cc-wt 40 --min-cc-tc 10 --min-cc-et 5 --val-tta --max-visual-cases 4
