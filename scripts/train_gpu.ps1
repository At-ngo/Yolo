param(
    [string]$Data = "data/cbc.yaml",
    [string]$Cfg = "cfg/training/cst-yolo.yaml",
    [string]$Hyp = "data/hyp.scratch.p5.yaml",
    [int]$Epochs = 150,
    [int]$BatchSize = 16,
    [int]$Workers = 8,
    [string]$Device = "0",
    [string]$Name = "cst-yolo-gpu",
    [switch]$Resume
)

$ErrorActionPreference = "Stop"

Write-Host "== Preflight =="
python scripts/preflight_check.py --data $Data

Write-Host "== Environment =="
python -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('cuda_version:', torch.version.cuda); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

if ($Resume) {
    Write-Host "== Resume training =="
    python train.py --resume
    exit $LASTEXITCODE
}

Write-Host "== Start training =="
python train.py `
  --workers $Workers `
  --device $Device `
  --batch-size $BatchSize `
  --data $Data `
  --img-size 640 640 `
  --cfg $Cfg `
  --name $Name `
  --hyp $Hyp `
  --epochs $Epochs `
  --exist-ok
