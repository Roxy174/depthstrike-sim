param(
    [string]$PythonExe,
    [switch]$Astra,
    [string]$OpenNIRuntime,
    [string]$CharacterFbx,
    [switch]$Rerun
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $venv = Join-Path $PSScriptRoot '.venv'
    if ($PythonExe) {
        & $PythonExe -m venv $venv
    } else {
        $registered = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($registered) { & py.exe -3.12 -m venv $venv }
        if (!$registered -or $LASTEXITCODE -ne 0) {
            & python.exe -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'
            if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 or pass -PythonExe.' }
            & python.exe -m venv $venv
        }
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create a Python 3.12 virtual environment.' }
}

$extras = 'demo'
if ($Astra -or $OpenNIRuntime) { $extras += ',astra,arm-runtime' }
if ($Rerun) { $extras += ',replay' }
Push-Location $PSScriptRoot
try {
    if ($CharacterFbx) {
        $source = (Resolve-Path -LiteralPath $CharacterFbx).Path
        if ([IO.Path]::GetExtension($source) -ine '.fbx') { throw 'Pass the original Mixamo X Bot FBX.' }
        $target = Join-Path $PSScriptRoot 'unity/class_project/Assets/AngryGroupmates/Models/Character/Body/X Bot.fbx'
        if (Test-Path -LiteralPath $target) {
            if ((Get-FileHash -LiteralPath $target).Hash -ne (Get-FileHash -LiteralPath $source).Hash) {
                throw 'The Unity character path already contains a different FBX.'
            }
        } else {
            Copy-Item -LiteralPath $source -Destination $target
        }
    }
    & $python -m pip install -e ".[$extras]"
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the game dependencies.' }

    if ($Astra -or $OpenNIRuntime) {
        $runtime = Join-Path $PSScriptRoot '.cache/openni2'
        if ($OpenNIRuntime -and !(Test-Path -LiteralPath (Join-Path $runtime 'OpenNI2.dll'))) {
            if (!(Test-Path -LiteralPath (Join-Path $OpenNIRuntime 'OpenNI2.dll')) -or
                !(Test-Path -LiteralPath (Join-Path $OpenNIRuntime 'OpenNI2/Drivers/orbbec.dll'))) {
                throw 'Pass the Windows x64 OpenNI runtime directory containing OpenNI2.dll and OpenNI2/Drivers/orbbec.dll.'
            }
            New-Item -ItemType Directory -Force -Path $runtime | Out-Null
            Get-ChildItem -LiteralPath $OpenNIRuntime | Copy-Item -Destination $runtime -Recurse
        }
        if (!(Test-Path -LiteralPath (Join-Path $runtime 'OpenNI2/Drivers/orbbec.dll'))) {
            throw 'Install the Orbbec Astra OpenNI SDK and pass its x64 runtime directory with -OpenNIRuntime.'
        }
        & $python scripts/download_pose_model.py --astra
        if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the Astra detection models.' }
    }
    & $python -c 'from depthstrike.config import load_config; from depthstrike import unity_worker; load_config("configs/intercept.json")'
    if ($LASTEXITCODE -ne 0) { throw 'The Unity tracking runtime could not be imported.' }
}
finally {
    Pop-Location
}
