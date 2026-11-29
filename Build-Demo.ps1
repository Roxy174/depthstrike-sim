param([string]$UnityEditor, [string]$PreparedProject)

$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot 'unity/class_project'
$editorVersion = (Get-Content -LiteralPath (Join-Path $project 'ProjectSettings/ProjectVersion.txt') -TotalCount 1).Split(' ')[1]
if (!$UnityEditor) {
    $UnityEditor = Join-Path $env:ProgramFiles "Unity/Hub/Editor/$editorVersion/Editor/Unity.exe"
}
if (!(Test-Path -LiteralPath $UnityEditor -PathType Leaf)) {
    throw "Unity $editorVersion is required. Pass -UnityEditor with the full path to Unity.exe."
}

if ($PreparedProject) {
    $prepared = (Resolve-Path -LiteralPath $PreparedProject).Path
    if (!(Test-Path -LiteralPath (Join-Path $prepared 'Library/PackageManager/ProjectCache'))) {
        throw 'The prepared Unity project needs a resolved local package cache.'
    }
    $paths = @('Assets','ProjectSettings','Packages/manifest.json') | ForEach-Object { Join-Path $project $_ }
    foreach ($file in Get-ChildItem -LiteralPath $paths -File -Recurse -Force) {
        $rel = $file.FullName.Substring($project.Length + 1)
        $other = Join-Path $prepared $rel
        if (!(Test-Path -LiteralPath $other -PathType Leaf) -or
            (Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath $other).Hash) {
            throw "The prepared Unity project differs from source at $rel. Sync these copies before building."
        }
    }
    $project = $prepared
}

$product = Join-Path $PSScriptRoot 'outputs/product-player/main'
$log = Join-Path $PSScriptRoot 'outputs/build-demo.log'
New-Item -ItemType Directory -Force -Path $product | Out-Null
$previousProduct = $env:DEPTHSTRIKE_PRODUCT_EXE
try {
    $env:DEPTHSTRIKE_PRODUCT_EXE = Join-Path $product 'AngryGroupmates.exe'
    & $UnityEditor -batchmode -quit -force-d3d11 -buildTarget StandaloneWindows64 -projectPath $project `
        -executeMethod BuildProductPlayer.Run -logFile $log | Out-Null
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $env:DEPTHSTRIKE_PRODUCT_EXE -PathType Leaf) -or
        !(Select-String -LiteralPath $log -SimpleMatch 'DEPTHSTRIKE PRODUCT PLAYER BUILT' -Quiet)) {
        throw "Unity build failed. See $log"
    }
    $runtime = @{ root = '../../..'; python = '.venv/Scripts/python.exe' } | ConvertTo-Json -Compress
    [IO.File]::WriteAllText((Join-Path $product 'DepthStrikeRuntime.json'), $runtime)
    Write-Output $env:DEPTHSTRIKE_PRODUCT_EXE
}
finally {
    $env:DEPTHSTRIKE_PRODUCT_EXE = $previousProduct
}
