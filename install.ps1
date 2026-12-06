# Shortcut for Windows: installs uv if missing, the commands with `uv tool install`
# and the two environments with `transcriber setup`.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   powershell -ExecutionPolicy Bypass -File install.ps1 --force
#
# No administrator rights needed. You install ffmpeg yourself:
#   winget install Gyan.FFmpeg
$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "==> Installing uv (official installer)"
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==> transcriber, transcribe-speakers, transcribe"
uv tool install --force --reinstall $repo
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Puts uv's command folder on the user's PATH (for new terminals).
uv tool update-shell

$bin = (uv tool dir --bin).Trim()
& (Join-Path $bin "transcriber.exe") setup @args
exit $LASTEXITCODE
