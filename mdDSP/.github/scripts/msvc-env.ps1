# Puts the 64-bit MSVC command-line environment (cl, link, INCLUDE, LIB, ...)
# into $GITHUB_ENV for the following steps of a Windows job. Replaces
# ilammy/msvc-dev-cmd@v1, whose newest release still declares the retired
# Node.js 20 runtime (Phase 9.7, CI-006). Only variables that vcvars64.bat
# adds or changes are exported.
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'No Visual Studio installation with the x64 C++ tools found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$before = @{}
Get-ChildItem env: | ForEach-Object { $before[$_.Name] = $_.Value }
$lines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed with exit code $LASTEXITCODE" }
$utf8 = New-Object System.Text.UTF8Encoding($false)  # no byte-order mark, in any PowerShell version
$exported = 0
foreach ($line in $lines) {
    if ($line -match '^([^=]+)=(.*)$') {
        $name = $Matches[1]; $value = $Matches[2]
        if ($before[$name] -ne $value) {
            [System.IO.File]::AppendAllText($env:GITHUB_ENV, "$name=$value`n", $utf8)
            $exported++
        }
    }
}
Write-Output "MSVC environment from $vcvars ($exported variables exported)"
