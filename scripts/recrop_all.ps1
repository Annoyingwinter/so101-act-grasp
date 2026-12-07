# 逐条（每条一个进程）重裁数据集，避免 SVT-AV1 编码器在低内存机器上 OOM。
#   .\scripts\recrop_all.ps1 -Src grasp_part -Dst grasp_cyl -Roi 0.05,0.05,0.555,0.53
param(
    [Parameter(Mandatory)] [string] $Src,
    [Parameter(Mandatory)] [string] $Dst,
    [Parameter(Mandatory)] [string] $Roi
)
# 不能用 Stop：PowerShell 5.1 会把 python 的 stderr（编码器日志）当成致命错误。只看 $LASTEXITCODE。
$ErrorActionPreference = "Continue"
$py = "C:\Users\Flexing\miniconda3\envs\lerobot\python.exe"
$env:PYTHONPATH = "C:\Users\Public\opencv_msmf"
$env:HF_HUB_OFFLINE = "1"
Set-Location E:\arm
$n = (Get-Content "E:\arm\datasets\$Src\meta\info.json" -Raw | ConvertFrom-Json).total_episodes
$start = 0
if (Test-Path "E:\arm\datasets\$Dst\meta\info.json") {
    $start = (Get-Content "E:\arm\datasets\$Dst\meta\info.json" -Raw | ConvertFrom-Json).total_episodes
}
for ($e = $start; $e -lt $n; $e++) {
    & $py E:\arm\scripts\recrop_dataset.py $Src $Dst --roi $Roi --episode $e 2>&1 |
        Where-Object { "$_" -match '旧俯视|完成|写入|Error|Traceback|SystemExit' } | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "ep$e 失败 (exit $LASTEXITCODE)" }
}
