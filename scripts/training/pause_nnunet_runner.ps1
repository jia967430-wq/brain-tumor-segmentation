$state = "D:\brain-tumor-segmentation\logs\train_state.json"

Get-Process -Name python -ErrorAction SilentlyContinue |
  Where-Object { $_.Path -like "*\\envs\\brats\\python.exe" } |
  ForEach-Object {
    try {
      $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine
      if ($cmd -match "train_nnunet_full.py|nnunetv2.run.run_training") {
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
      }
    } catch {}
  }

if (Test-Path $state) {
  $s = Get-Content $state -Raw | ConvertFrom-Json
  $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  $s.active_pid = $null
  $s.active_log = $null
  $s.last_heartbeat_at = $now
  if (-not $s.events) { $s | Add-Member -Name events -MemberType NoteProperty -Value @() }
  $s.events += "[$now] Runner paused via pause_nnunet_runner.ps1"
  $s | ConvertTo-Json -Depth 6 | Set-Content $state -Encoding UTF8
}

Write-Output "nnUNet runner paused"
