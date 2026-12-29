# Public, unsigned build. No official signing material is required.
param([Parameter(Mandatory=$true)][string]$Archive)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root 'runtime\.venv\Scripts\python.exe'
$inputZip = (Resolve-Path -LiteralPath $Archive).ProviderPath
$package = Join-Path $PSScriptRoot 'win-x64\FacePort-3.1.0-win-x64.zip'
if ($inputZip -eq $package -or (Test-Path -LiteralPath ($package + '.sig'))) {
    throw 'Build in a separate checkout. Keep the signed release outside the output directory.'
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create runtime\.venv and install release\requirements-build.txt first. See BUILD.md.'
}
Push-Location -LiteralPath $root
try {
    & $python -B -I -X utf8 release/extract_assets.py $inputZip
    if ($LASTEXITCODE) { throw 'Asset or PlayHome plugin verification failed' }
    & ./launcher/build.ps1
    if ($LASTEXITCODE) { throw 'Launcher build failed' }
    New-Item -ItemType Directory -Path (Join-Path $root 'H31') -Force | Out-Null
    & $python -B -I -X utf8 release/pack25.py
    if ($LASTEXITCODE) { throw 'Packaging failed' }
    $out = Split-Path $package -Parent
    foreach ($notice in @('LICENSE.md', 'NOTICE.md')) {
        Copy-Item -LiteralPath (Join-Path $root $notice) -Destination $out
    }
    Write-Host "Local build only (no official update signature): $package"
    Get-FileHash -LiteralPath $package -Algorithm SHA256
} finally {
    Pop-Location
}
