param(
    [Parameter(Mandatory = $true)]
    [string]$Data,
    [string]$Device = "0",
    [int]$Epochs = 150,
    [int]$ImgSize = 640,
    [int]$Batch = 8,
    [int]$Workers = 2,
    [string]$Optimizer = "AdamW",
    [double]$LearningRate = 0.0001,
    [double]$WeightDecay = 0.0001,
    [string]$Name = "LFR-DETR"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

& $Python (Join-Path $Root "train.py") `
    --cfg (Join-Path $Root "configs\LFR_DETR.yaml") `
    --data $Data `
    --epochs $Epochs `
    --imgsz $ImgSize `
    --batch $Batch `
    --workers $Workers `
    --optimizer $Optimizer `
    --lr0 $LearningRate `
    --weight-decay $WeightDecay `
    --device $Device `
    --project (Join-Path $Root "runs\train") `
    --name $Name
