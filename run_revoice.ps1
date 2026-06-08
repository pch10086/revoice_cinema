$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir
if (-not $env:REVOICE_PORT) {
  $env:REVOICE_PORT = "7861"
}
python .\web_app.py
