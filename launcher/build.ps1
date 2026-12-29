# Rebuild the local GUI and its icon. Run from Windows PowerShell or PowerShell 7.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.\runtime\.venv\Scripts\python.exe'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
Push-Location -LiteralPath $root
try {
    & $python -B -I -X utf8 launcher/icon.py
    if ($LASTEXITCODE -ne 0) { throw 'Icon rendering failed' }
    & $compiler /nologo /warnaserror /codepage:65001 /target:winexe /optimize+ /platform:x64 /win32icon:faceport.ico /win32manifest:launcher\app.manifest /reference:System.Drawing.dll /reference:System.Windows.Forms.dll /reference:System.IO.Compression.dll /reference:System.IO.Compression.FileSystem.dll /resource:launcher\updates.xml,UpdatePublicKey /resource:ph_runtime\FacePort.PH.FemaleMaker.dll,FacePort.PH.FemaleMaker.dll /resource:ph_runtime\FacePort.PH.M3.dll,FacePort.PH.M3.dll /out:FacePort.exe launcher\Plugins31.cs launcher\FacePort.cs launcher\Bootstrap.cs launcher\Update.cs
    if ($LASTEXITCODE -ne 0) { throw 'Launcher compilation failed' }
    Get-FileHash -Algorithm SHA256 FacePort.exe,faceport.ico | Select-Object Path,Hash
} finally {
    Pop-Location
}
