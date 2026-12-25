param(
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Release = Join-Path $RepoRoot "dist\manga-remaker-ui"
$Stamp = Get-Date -Format yyyyMMddHHmmssfff
$DistRoot = Join-Path $RepoRoot "dist\candidate-$Stamp"

Write-Host "[package] 工作区根目录: $RepoRoot"
Write-Host "[package] 目标发布目录: $DistRoot"

if (-not $SkipBuild) {
    Write-Host "[package] 执行 cargo build --release --locked ..."
    Push-Location -LiteralPath $RepoRoot
    try {
        & cargo build --release --locked
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release --locked 失败，退出码: $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[package] 已指定 -SkipBuild，跳过 release 构建。"
}

# 严格白名单：仅收集发布所需的主程序、已验证模型、启动脚本与文档。
# 明确排除 target\ 其余文件、Python 环境、temp_*、.snapshots\、.mcp-trash\ 与任何用户漫画数据。
$ItemsToCopy = @(
    @{ Source = "target\release\manga-remaker-ui.exe"; Dest = "manga-remaker-ui.exe" },
    @{ Source = "target\release\DirectML.dll"; Dest = "DirectML.dll" },
    @{ Source = "models\dinov2_vits14.onnx"; Dest = "models\dinov2_vits14.onnx" },
    @{ Source = "models\mangajanai_x2.onnx"; Dest = "models\mangajanai_x2.onnx" },
    @{ Source = "models\koharu.safetensors"; Dest = "models\koharu.safetensors" },
    @{ Source = "models\roma.pt"; Dest = "models\roma.pt" },
    @{ Source = "scripts\koharu_layout.py"; Dest = "scripts\koharu_layout.py" },
    @{ Source = "models\matcher_resnet50.onnx";        Dest = "models\matcher_resnet50.onnx" },
    @{ Source = "models\bubble_unet.onnx";             Dest = "models\bubble_unet.onnx" },
    @{ Source = "models\ctd.onnx";                     Dest = "models\ctd.onnx" },
    @{ Source = "models\xfeat_backbone.onnx";          Dest = "models\xfeat_backbone.onnx" },
    @{ Source = "models\xfeat_backbone.onnx.data";     Dest = "models\xfeat_backbone.onnx.data" },
    @{ Source = "start-rust.bat";                      Dest = "start-rust.bat" },
    @{ Source = "LICENSE";                             Dest = "LICENSE" },
    @{ Source = "THIRD_PARTY_NOTICES.md";              Dest = "THIRD_PARTY_NOTICES.md" },
    @{ Source = "docs\RELEASE_NOTES.md";               Dest = "docs\RELEASE_NOTES.md" },
    @{ Source = "docs\config.example.v2.json";         Dest = "docs\config.example.v2.json" }
)

# Only the offline model code and its notices, never the Python environment.
$Vision = Join-Path $RepoRoot "scripts\vision"
foreach ($file in Get-ChildItem -LiteralPath $Vision -Recurse -File) {
    if ($file.Extension -eq '.py' -or $file.Name -in @('LICENSE','LICENSE.md','NOTICE','config.json','VERSIONS.txt')) {
        $rel = $file.FullName.Substring($RepoRoot.Length+1)
        $ItemsToCopy += @{ Source = $rel; Dest = $rel }
    }
}

foreach ($item in $ItemsToCopy) {
    $srcPath = Join-Path $RepoRoot $item.Source
    if (-not (Test-Path -LiteralPath $srcPath -PathType Leaf)) {
        throw "缺少必需发布文件: $srcPath"
    }
}

# Reject LF-only Windows launchers before replacing a working release.
$launcher = [IO.File]::ReadAllText((Join-Path $RepoRoot "start-rust.bat"))
if ($launcher -match "(?<!\r)\n") {
    throw "start-rust.bat requires CRLF line endings"
}
New-Item -ItemType Directory -Path $DistRoot -Force | Out-Null

$HashLines = New-Object System.Collections.Generic.List[string]

foreach ($item in $ItemsToCopy) {
    $srcPath = Join-Path $RepoRoot $item.Source
    $dstPath = Join-Path $DistRoot $item.Dest
    $dstDir = Split-Path -Parent $dstPath
    if (-not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    }
    Copy-Item -LiteralPath $srcPath -Destination $dstPath -Force
    $hash = (Get-FileHash -LiteralPath $dstPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $relPath = $item.Dest -replace "\\", "/"
    $HashLines.Add("$hash  $relPath")
    Write-Host "[package] 已复制: $relPath ($hash)"
}

$SumsPath = Join-Path $DistRoot "SHA256SUMS.txt"
[System.IO.File]::WriteAllLines($SumsPath, $HashLines, [System.Text.UTF8Encoding]::new($false))

# Validate only the staged files. A failure leaves the active release untouched.
# Use Start-Process -Wait because GUI-subsystem executables return immediately under `&` in PowerShell.
$checkOut = Join-Path ([IO.Path]::GetTempPath()) "manga-check-out-$Stamp.txt"
$checkErr = Join-Path ([IO.Path]::GetTempPath()) "manga-check-err-$Stamp.txt"
try {
    $checkProc = Start-Process -FilePath (Join-Path $DistRoot "manga-remaker-ui.exe") `
        -ArgumentList "--check-models" `
        -Wait -PassThru -NoNewWindow `
        -RedirectStandardOutput $checkOut `
        -RedirectStandardError $checkErr
    if (Test-Path -LiteralPath $checkOut) { Get-Content -LiteralPath $checkOut | Write-Host }
    if (Test-Path -LiteralPath $checkErr) { Get-Content -LiteralPath $checkErr | Write-Host }
    if ($checkProc.ExitCode -ne 0) { throw "Packaged model smoke test failed: $($checkProc.ExitCode)" }
} finally {
    Remove-Item -LiteralPath $checkOut,$checkErr -ErrorAction SilentlyContinue
}
$Backup = Join-Path $RepoRoot "dist\manga-remaker-ui-backup-$Stamp"
if (Test-Path -LiteralPath $Release) {
    $existing = Get-Item -LiteralPath $Release
    if ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing to move linked release directory" }
    if ($existing.FullName -ne [IO.Path]::GetFullPath((Join-Path $RepoRoot 'dist/manga-remaker-ui'))) { throw "Unexpected release path" }
    Move-Item -LiteralPath $Release -Destination $Backup -ErrorAction Stop
}
try {
    Move-Item -LiteralPath $DistRoot -Destination $Release -ErrorAction Stop
} catch {
    if ((Test-Path -LiteralPath $Backup) -and !(Test-Path -LiteralPath $Release)) {
        Move-Item -LiteralPath $Backup -Destination $Release
    }
    throw
}
$SumsPath=Join-Path $Release "SHA256SUMS.txt"
Write-Host "[package] $Release"
$PackagedModels = @($ItemsToCopy | Where-Object { $_.Dest -like "models\*" } | ForEach-Object { $_.Dest -replace "\\", "/" })
Write-Host "[package] 已打包模型文件 ($($PackagedModels.Count)): $($PackagedModels -join ', ')"
Write-Host "[package] 已生成校验清单: $SumsPath"
Write-Host "[package] 发布打包完成（共 $($ItemsToCopy.Count) 个文件 + SHA256SUMS.txt）。"
