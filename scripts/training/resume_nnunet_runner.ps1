param(
  [string]$Folds = "2,3,4",
  [int]$NProcDA = 1,
  [int]$Hd95Every = 1,
  [int]$Hd95ValBatches = 0,
  [int]$Hd95FullEvery = 1
)

$python = "D:\kk\conda\envs\brats\python.exe"
$repo = "D:\brain-tumor-segmentation"
$out = "$repo\logs\runner_stdout.log"
$err = "$repo\logs\runner_stderr.log"

$env:NNUNET_FOLDS = $Folds
$env:nnUNet_n_proc_DA = "$NProcDA"
$env:NNUNET_HD95_EVERY = "$Hd95Every"
$env:NNUNET_HD95_VAL_BATCHES = "$Hd95ValBatches"
$env:NNUNET_HD95_FULL_EVERY = "$Hd95FullEvery"

Start-Process -FilePath $python -ArgumentList "scripts/training/train_nnunet_full.py" -WorkingDirectory $repo -RedirectStandardOutput $out -RedirectStandardError $err | Out-Null
Write-Output "nnUNet runner resumed (folds=$Folds, nnUNet_n_proc_DA=$NProcDA, hd95_every=$Hd95Every, hd95_val_batches=$Hd95ValBatches, hd95_full_every=$Hd95FullEvery)"
