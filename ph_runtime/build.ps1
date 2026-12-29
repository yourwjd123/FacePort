# Optional developer build. The standard public build recovers the original
# plugins from the verified release. This command never installs into the game.
param([Parameter(Mandatory=$true)][ValidateNotNullOrEmpty()][string]$Game)
$ErrorActionPreference = 'Stop'
$gameRoot = (Resolve-Path -LiteralPath $Game -ErrorAction Stop).ProviderPath
$managed = Join-Path $gameRoot 'PlayHome64bit_Data\Managed'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$refs = 'mscorlib.dll','System.dll','System.Core.dll','UnityEngine.dll','UnityEngine.UI.dll','UnityEngine.UI.Translation.dll','Assembly-CSharp.dll','IllusionPlugin.dll'
$arguments = foreach ($file in $refs) {
    $dll = Join-Path $managed $file
    if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { throw "Missing game reference $dll" }
    '/reference:' + $dll
}
if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) { throw "Missing compiler $compiler" }
if (((Get-Item -LiteralPath $PSScriptRoot).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
    throw 'Use a regular checkout outside the game directory.'
}
$folder = Join-Path $PSScriptRoot ('build-' + [Guid]::NewGuid().ToString('N'))
if ($folder.StartsWith($gameRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a checkout outside the game directory.'
}
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
$targets = [ordered]@{
    'FacePort.PH.FemaleMaker.dll' = @('FemaleMaker.cs')
    'FacePort.PH.M3.dll' = @('LiveHead.cs', 'Motion.cs', 'Swing.cs')
}
foreach ($name in $targets.Keys) {
    $output = Join-Path $folder $name
    $sources = @(foreach ($file in $targets[$name]) { Join-Path $PSScriptRoot $file })
    & $compiler /nologo /noconfig /nostdlib+ /target:library /codepage:65001 /warnaserror+ /optimize+ "/out:$output" @arguments @sources
    if ($LASTEXITCODE) { throw "PlayHome plugin compilation failed for $name" }
    Get-FileHash -LiteralPath $output -Algorithm SHA256 | Format-List Path,Hash
}
Write-Host 'Developer artifacts only. Rebuilds can have different hashes.'
Write-Host 'For a fork, re-pin both SHA-256 digests in phconfig31.PLUGINS and refresh the module pins before embedding the new DLLs.'
Write-Host 'Keep developer builds separate from official update packages.'
