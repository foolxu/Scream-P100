[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Data,
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,
    [string]$HostName = "127.0.0.1",
    [string]$Config,
    [string]$Strata
)

$ErrorActionPreference = "Stop"
$dataPath = [IO.Path]::GetFullPath($Data)
$configPath = if ($Config) { [IO.Path]::GetFullPath($Config) } else { Join-Path $dataPath "profile.json" }
$strataPath = if ($Strata) { [IO.Path]::GetFullPath($Strata) } else { Join-Path $dataPath "strata-v0.2.28" }
$python = Join-Path $strataPath ".venv\Scripts\python.exe"
$terminalPath = Join-Path $strataPath "terminal"
$server = Join-Path $terminalPath "serve\server.py"

function Write-Info([string]$Message) { Write-Host "run.ps1: $Message" }

if (-not (Test-Path -LiteralPath $configPath)) { throw "No $configPath; run .\setup.ps1 first." }
if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $server)) {
    throw "Strata's server or virtual environment is missing under $strataPath; run .\setup.ps1 first."
}

$configObject = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
if (-not $configObject.exe) { throw "$configPath has no engine executable configured." }
$exePath = [IO.Path]::GetFullPath([string]$configObject.exe)
if (-not (Test-Path -LiteralPath $exePath)) { throw "The engine $exePath configured in $configPath is missing." }

$cudaRoot = if ($env:CUDA) { $env:CUDA } elseif ($env:CUDA_PATH) { $env:CUDA_PATH } else { $null }
if ($cudaRoot) {
    $cudaBin = Join-Path $cudaRoot "bin"
    if (Test-Path $cudaBin) { $env:PATH = "$cudaBin;$env:PATH" }
}

$modelName = [string]$configObject.model_name
$kind = if ($configObject.family -eq "qwen4") {
    "qwen4"
} elseif ($modelName -like "*q4_k_xl*") {
    "q4"
} elseif ($modelName -like "*edge0*") {
    "edge0"
} elseif ($configObject.env.FNX_PLE_RAM -eq "0") {
    "lowram"
} else {
    "default"
}
$heldGiB = switch ($kind) {
    "qwen4" { 40 }
    "q4" { 70 }
    "edge0" { 80 }
    "lowram" { 46 }
    default { 85 }
}
$os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
$availableGiB = [int][Math]::Floor($os.FreePhysicalMemory / 1MB)
if ($availableGiB -lt ($heldGiB - 5)) {
    Write-Info "WARNING: $availableGiB GiB of RAM is available; the engine holds about $heldGiB GiB once loaded."
}

$nvsmi = Get-Command nvidia-smi.exe, nvidia-smi -ErrorAction SilentlyContinue | Select-Object -First 1
if ($nvsmi -and $configObject.gpu) {
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $rows = & $nvsmi.Source --query-gpu=index,memory.used --format=csv,noheader,nounits -i ([string]$configObject.gpu)
        $queryExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($queryExitCode -eq 0) {
        $busy = foreach ($row in $rows) {
            $parts = $row -split ',\s*'
            if ($parts.Count -ge 2 -and [long]$parts[1] -gt 1000) { "card $($parts[0]): $($parts[1]) MiB" }
        }
        if ($busy) { Write-Info "WARNING: GPU memory is already in use: $($busy -join '; ')" }
    } else {
        Write-Info "WARNING: nvidia-smi could not query configured cards $($configObject.gpu)."
    }
}

Write-Info "Strata server: http://${HostName}:$Port using $configPath (model load takes about a minute for Qwen4)."
Push-Location $terminalPath
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $python $server --engine strata --config $configPath --port "$Port" --host $HostName
    $serverExitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousErrorActionPreference
    Pop-Location
}
if ($serverExitCode -ne 0) { throw "Strata's server exited with code $serverExitCode." }
