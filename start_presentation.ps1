# ===========================================================================
#  CarePulse AI - presentation launcher
#  1) starts the web server (its own window, models load in ~10-30 s)
#  2) waits until the API is healthy
#  3) opens the dashboard in Microsoft Edge
#
#  Run it (right-click > "Run with PowerShell", or in PowerShell):
#     powershell -ExecutionPolicy Bypass -File .\start_presentation.ps1
# ===========================================================================
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# Quieter console (drops ultralytics' per-frame info/deprecation chatter)
$env:YOLO_VERBOSE = 'False'

# --- Locate Python ---------------------------------------------------------
$pyExe = $null
$pyPre = @()
if (Get-Command python -ErrorAction SilentlyContinue) { $pyExe = 'python' }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $pyExe = 'py'; $pyPre = @('-3') }
if (-not $pyExe) {
    Write-Host 'Python was not found. Install Python 3.10-3.12 and add it to PATH.' -ForegroundColor Red
    Read-Host 'Press Enter to close'; exit 1
}

& $pyExe @pyPre -c "import flask, cv2, numpy, ultralytics" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Required packages are missing in this Python.' -ForegroundColor Yellow
    Write-Host 'Install them once, then run this script again:' -ForegroundColor Yellow
    Write-Host '   python run.py web' -ForegroundColor Cyan
    Read-Host 'Press Enter to close'; exit 1
}

# --- Choose a free port (so we always open the right URL) -------------------
function Test-PortFree([int]$p) {
    $client = New-Object Net.Sockets.TcpClient
    try { $client.Connect('127.0.0.1', $p); $client.Close(); return $false }
    catch { return $true }
}
$port = 5000
while (-not (Test-PortFree $port) -and $port -lt 5020) { $port++ }
$url = "http://127.0.0.1:$port"

# --- Start the server in its own window ------------------------------------
Write-Host "Starting CarePulse AI on $url  (loading AI models, please wait)..." -ForegroundColor Cyan
$serverArgs = $pyPre + @('app.py', '--port', "$port", '--no-browser')
$server = Start-Process -FilePath $pyExe -ArgumentList $serverArgs -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Normal

# --- Wait until the server answers /api/health -----------------------------
$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Milliseconds 500
    if ($server.HasExited) { break }
    try {
        $res = Invoke-WebRequest -UseBasicParsing -Uri "$url/api/health" -TimeoutSec 2
        if ($res.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
}
if (-not $ready) {
    Write-Host 'The server did not become ready. Check the server window for errors.' -ForegroundColor Red
    Read-Host 'Press Enter to close'; exit 1
}

# --- Open Microsoft Edge ---------------------------------------------------
$edge = $null
$edgeCmd = Get-Command msedge -ErrorAction SilentlyContinue
if ($edgeCmd) { $edge = $edgeCmd.Source }
else {
    foreach ($p in @(
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
    )) { if (Test-Path -LiteralPath $p) { $edge = $p; break } }
}
if ($edge) { Start-Process -FilePath $edge -ArgumentList '--new-window', $url }
else { Write-Host 'Microsoft Edge not found - opening in the default browser.' -ForegroundColor Yellow; Start-Process $url }

Write-Host ''
Write-Host "CarePulse AI is live:  $url" -ForegroundColor Green
Write-Host 'Login:  username admin   /   password civil' -ForegroundColor Green
Write-Host 'Tip: click "Input" on the video card to switch to Simulation (scripted full-feature demo).' -ForegroundColor Yellow
Write-Host 'To stop: close the server window (or press Ctrl+C in it).' -ForegroundColor Yellow
