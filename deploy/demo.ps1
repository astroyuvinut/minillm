param(
    [int]$Port = 8100,
    [string]$Python = "python",
    [string]$Site = "https://astroyuvinut.github.io/minillm/",
    [string]$Int8 = "w8a16"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) { $cloudflared = Join-Path ${env:ProgramFiles(x86)} "cloudflared\cloudflared.exe" }
if (-not (Test-Path $cloudflared)) { throw "cloudflared not found. Install it with: winget install --id Cloudflare.cloudflared" }

$origin = ([Uri]$Site).GetLeftPart([UriPartial]::Authority)
$logs = Join-Path ([IO.Path]::GetTempPath()) "minillm-demo"
New-Item -ItemType Directory -Force $logs | Out-Null
$engineLog = Join-Path $logs "engine.log"
$tunnelLog = Join-Path $logs "tunnel.log"

$engineArgs = "-m minillm.server.app --port $Port --cors-origins $origin"
if ($Int8) { $engineArgs += " --int8 $Int8" }

$engine = $null
$tunnel = $null
try {
    Write-Host "Loading the engine on port $Port..."
    $engine = Start-Process $Python -ArgumentList $engineArgs -WorkingDirectory $root -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $logs "engine.out") -RedirectStandardError $engineLog
    $deadline = (Get-Date).AddMinutes(5)
    while ($true) {
        if ($engine.HasExited) { throw "The engine exited. See $engineLog" }
        try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; break } catch { }
        if ((Get-Date) -gt $deadline) { throw "The engine did not start within 5 minutes. See $engineLog" }
        Start-Sleep -Seconds 2
    }

    Write-Host "Opening a Cloudflare quick tunnel..."
    $tunnel = Start-Process $cloudflared -ArgumentList "tunnel --no-autoupdate --url http://127.0.0.1:$Port" -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $logs "tunnel.out") -RedirectStandardError $tunnelLog
    $url = $null
    $deadline = (Get-Date).AddMinutes(1)
    while (-not $url) {
        if ($tunnel.HasExited) { throw "cloudflared exited. See $tunnelLog" }
        if ((Get-Date) -gt $deadline) { throw "No tunnel address after a minute. See $tunnelLog" }
        $match = Select-String -Path $tunnelLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($match) { $url = $match.Matches[0].Value } else { Start-Sleep -Milliseconds 500 }
    }

    $deadline = (Get-Date).AddMinutes(1)
    while (-not (Select-String -Path $tunnelLog -Pattern "Registered tunnel connection" -Quiet -ErrorAction SilentlyContinue)) {
        if ($tunnel.HasExited) { throw "cloudflared exited. See $tunnelLog" }
        if ((Get-Date) -gt $deadline) { throw "The tunnel did not connect within a minute. See $tunnelLog" }
        Start-Sleep -Milliseconds 500
    }

    Write-Host "Waiting for the address to become reachable..."
    Start-Sleep -Seconds 10
    $reachable = $false
    $deadline = (Get-Date).AddSeconds(90)
    while (-not $reachable -and (Get-Date) -lt $deadline) {
        try { Invoke-RestMethod "$url/health" -TimeoutSec 5 | Out-Null; $reachable = $true } catch { Start-Sleep -Seconds 3 }
    }

    Write-Host ""
    if (-not $reachable) {
        Write-Host "The address did not answer from this machine yet; it can take a minute to propagate." -ForegroundColor Yellow
    }
    Write-Host "Live console:  ${Site}?api=$url" -ForegroundColor Green
    Write-Host "API endpoint:  $url"
    Write-Host ""
    Write-Host "Press Ctrl+C to stop the engine and close the tunnel."
    Wait-Process -Id $engine.Id
}
finally {
    foreach ($p in @($tunnel, $engine)) {
        if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    }
}
