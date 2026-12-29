[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Data,
    [ValidateSet("iq3_s", "q4_k_xl", "edge0", "qwen4_35b")]
    [string]$Model = "iq3_s",
    [string]$Models,
    [string]$Strata,
    [switch]$NoPictures,
    [switch]$PicturesGpu,
    [switch]$CpuExperts,
    [double]$RoutePrior = 0,
    [ValidateSet(32, 64, 96)]
    [int]$Ram = 96,
    [switch]$Coder,
    [switch]$Fast,
    [string]$Gpu,
    [switch]$Check
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$dataPath = [IO.Path]::GetFullPath($Data)
$modelsPath = if ($Models) { [IO.Path]::GetFullPath($Models) } else { Join-Path $dataPath "models" }
$strataPath = if ($Strata) { [IO.Path]::GetFullPath($Strata) } else { Join-Path $dataPath "strata-v0.2.28" }
$strataTerminalPath = Join-Path $strataPath "terminal"
$prepPath = Join-Path $dataPath "prep"
$profilePath = Join-Path $dataPath "profile.json"
$llamaPath = Join-Path $root "third_party\llama.cpp"
$strataRepo = "https://github.com/Niko1221/Strata.git"
$strataTag = "v0.2.28"
$strataCommit = "e654c31512de7dce66cd767c210ffb28d8e26fb9"
$hfToken = $env:HF_TOKEN
$python = (Get-Command python.exe, python -ErrorAction SilentlyContinue | Select-Object -First 1).Source
$git = (Get-Command git.exe, git -ErrorAction SilentlyContinue | Select-Object -First 1).Source
$curl = (Get-Command curl.exe -ErrorAction SilentlyContinue).Source
$gpuList = "0,1"
$todoCount = 0

$modelDefinitions = @{
    iq3_s = @(
        @{ Name = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"; Size = 54817524224L; Sha = "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3"; Url = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" },
        @{ Name = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"; Size = 28800138432L; Sha = "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"; Url = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" }
    )
    q4_k_xl = @(
        @{ Name = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"; Size = 10946618L; Sha = "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858"; Url = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/084c631ac221016019d6e0a863afe92d90edd3b0/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" },
        @{ Name = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"; Size = 49720539552L; Sha = "45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4"; Url = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/084c631ac221016019d6e0a863afe92d90edd3b0/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf" },
        @{ Name = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf"; Size = 32803030176L; Sha = "8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82"; Url = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/084c631ac221016019d6e0a863afe92d90edd3b0/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf" },
        @{ Name = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf"; Size = 28800138432L; Sha = "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36"; Url = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/084c631ac221016019d6e0a863afe92d90edd3b0/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf" }
    )
    qwen4_35b = @(
        @{ Name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"; Size = 24719106144L; Sha = "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"; Url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" },
        @{ Name = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"; Size = 11520258240L; Sha = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"; Url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" },
        @{ Name = "mmproj-BF16.gguf"; Size = 902822144L; Sha = "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"; Url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf" }
    )
}

$edgeFiles = @(
    @{ Name = "edge0-145b/model-skeleton.gguf"; Size = 5991569248L; Sha = "ab49fbe7590cdcda45fbe0bd42c6a70b951d594a00eb158d7df0b72f"; Url = "https://huggingface.co/Edge0/Edge0-145B-NVFP4/resolve/cf9b3679e7da201a658a694e1730607193f2b032/model-skeleton.gguf" },
    @{ Name = "edge0-145b/experts.bin"; Size = 47563800576L; Sha = "a39b0c127983b85d07326c8bad49260d6b475293b46e4166428c91a765ee593a"; Url = "https://huggingface.co/Edge0/Edge0-145B-NVFP4/resolve/cf9b3679e7da201a658a694e1730607193f2b032/experts.bin" },
    @{ Name = "edge0-145b/latent_dense_q8.bin"; Size = 3743416320L; Sha = "fbb25caaa0dcf45ef62f1a4945dcf98a53a166934a3b461b166fbafa831d87ca"; Url = "https://huggingface.co/Edge0/Edge0-145B-NVFP4/resolve/cf9b3679e7da201a658a694e1730607193f2b032/latent_dense_q8.bin" },
    @{ Name = "edge0-145b/labels.bin"; Size = 98304L; Sha = "ce9b4a20b92c5c866e65d84a3884c104986522471cf11cc5f797a153affbcc06"; Url = "https://huggingface.co/Edge0/Edge0-145B-NVFP4/resolve/cf9b3679e7da201a658a694e1730607193f2b032/labels.bin" }
)
function Write-Info([string]$Message) { Write-Host "setup.ps1: $Message" }
function Write-Todo([string]$Message) { $script:todoCount++; Write-Info "to do: $Message" }

function Invoke-Checked {
    param([string]$File, [string[]]$Arguments, [string]$WorkingDirectory)
    if ($WorkingDirectory) { Push-Location $WorkingDirectory }
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $File @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
        if ($WorkingDirectory) { Pop-Location }
    }
    if ($exitCode -ne 0) { throw "$File failed with exit code $exitCode" }
}

function Get-FileUnixTime([string]$Path) {
    $lastWriteTimeUtc = [IO.File]::GetLastWriteTimeUtc($Path)
    return ([DateTimeOffset]$lastWriteTimeUtc).ToUnixTimeSeconds()
}

function Test-Verified([hashtable]$File) {
    $path = Join-Path $modelsPath $File.Name
    $verifiedPath = Join-Path $modelsPath ".verified"
    if (-not (Test-Path -LiteralPath $path) -or -not (Test-Path -LiteralPath $verifiedPath)) { return $false }
    $expected = "{0} {1} {2}" -f $File.Name, (Get-Item -LiteralPath $path).Length, (Get-FileUnixTime $path)
    return [bool](Select-String -LiteralPath $verifiedPath -SimpleMatch -Quiet -Pattern $expected)
}

function Add-Verified([hashtable]$File, [string]$Path) {
    $record = "{0} {1} {2}" -f $File.Name, (Get-Item -LiteralPath $Path).Length, (Get-FileUnixTime $Path)
    Add-Content -LiteralPath (Join-Path $modelsPath ".verified") -Value $record -Encoding ascii
}

function Get-DriveFreeBytes([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    $rootPath = [IO.Path]::GetPathRoot($full)
    if (-not $rootPath) { return [long]0 }
    return [long]([IO.DriveInfo]::new($rootPath).AvailableFreeSpace)
}

function Format-GB([long]$Bytes) { return "{0:N1} GB" -f ($Bytes / 1e9) }

function Invoke-StrataTool([string[]]$Arguments) {
    $venvPython = Join-Path $strataPath ".venv\Scripts\python.exe"
    $oldGgufPath = $env:STRATA_GGUF_PY
    $env:STRATA_GGUF_PY = Join-Path $llamaPath "gguf-py"
    try {
        Invoke-Checked $venvPython $Arguments $strataTerminalPath
    } finally {
        $env:STRATA_GGUF_PY = $oldGgufPath
    }
}

function Get-P100Selection {
    if ($Gpu) { return $Gpu }
    $nvsmi = Get-Command nvidia-smi.exe, nvidia-smi -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $nvsmi) {
        Write-Info "WARNING: nvidia-smi is unavailable; the profile will use cards 0,1"
        return "0,1"
    }
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $rows = & $nvsmi.Source --query-gpu=index,name,memory.used --format=csv,noheader,nounits
        $queryExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($queryExitCode -ne 0) {
        Write-Info "WARNING: nvidia-smi could not query GPUs; the profile will use cards 0,1"
        return "0,1"
    }
    $cards = foreach ($row in $rows) {
        $parts = $row -split ',\s*'
        if ($parts.Count -ge 3 -and $parts[1] -match "P100") {
            [pscustomobject]@{ Index = [int]$parts[0]; Name = $parts[1]; Used = [long]$parts[2] }
        }
    }
    if ($cards.Count -lt 2) {
        Write-Info "WARNING: nvidia-smi shows fewer than two Tesla P100; the profile will use cards 0,1"
        return "0,1"
    }
    $selected = @($cards | Sort-Object Used, Index | Select-Object -First 2)
    $selection = "{0},{1}" -f $selected[0].Index, $selected[1].Index
    if ($cards.Count -gt 2) { Write-Info "Selected P100 cards $selection from $($cards.Count) cards with the least VRAM in use (Windows NUMA topology is not used)." }
    else { Write-Info "Selected two Tesla P100 cards: $selection" }
    return $selection
}

function Get-MemoryGiB {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    return [int][Math]::Floor($os.TotalVisibleMemorySize / 1MB)
}

function Ensure-Strata {
    $head = $null
    $hasCheckout = $false
    if (Test-Path (Join-Path $strataPath ".git")) {
        $previousErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $head = & $git -C $strataPath rev-parse -q --verify HEAD 2>$null
            $gitExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        $hasCheckout = $gitExitCode -eq 0 -and $head
    }
    if ($hasCheckout -and (Test-Path (Join-Path $strataPath ".venv\.setup-ok"))) {
        Write-Info "ok: Strata at $strataPath"
    } elseif ($Check) {
        Write-Todo "Strata $strataTag into $strataPath, and its .venv"
        return $false
    } else {
        if (-not $hasCheckout) {
            if (Test-Path $strataPath) {
                $existing = Get-ChildItem -LiteralPath $strataPath -Force -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($existing) { throw "$strataPath exists and is not an empty directory or a git checkout." }
            }
            $strataParent = Split-Path -Parent $strataPath
            if (-not (Test-Path $strataParent)) {
                New-Item -ItemType Directory -Force -Path $strataParent | Out-Null
            }
            Write-Info "cloning Strata $strataTag into $strataPath"
            Invoke-Checked $git @("clone", "--quiet", "--depth", "1", "--branch", $strataTag, $strataRepo, $strataPath)
        }
        Write-Info "creating Strata's Python environment"
        Invoke-Checked $python @("-m", "venv", (Join-Path $strataPath ".venv"))
        $venvPython = Join-Path $strataPath ".venv\Scripts\python.exe"
        Invoke-Checked $venvPython @("-m", "pip", "install", "-q", "-r", (Join-Path $strataTerminalPath "requirements.txt"))
        New-Item -ItemType File -Force -Path (Join-Path $strataPath ".venv\.setup-ok") | Out-Null
    }

    if ($hasCheckout) {
        $actualCommit = (& $git -C $strataPath rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $strataCommit) {
            throw "$strataPath is at $actualCommit, not Strata $strataTag ($strataCommit)."
        }
    }

    if ($Model -eq "qwen4_35b") {
        $dialect = Join-Path $strataTerminalPath "serve\qwen4_dialect.py"
        $kind = Join-Path $strataTerminalPath "serve\qwen4_kind.py"
        $knowsQwen4 = (Test-Path $dialect) -and (Test-Path $kind)
        if ($knowsQwen4) {
            Write-Info "ok: Strata's server knows Qwen4"
        } elseif ($Check) {
            Write-Todo "teach Strata's server Qwen4's template (engine-q35/serve_qwen4.py)"
        } else {
            Invoke-Checked $python @((Join-Path $root "engine-q35\serve_qwen4.py"), $strataPath)
        }
    }
    return $true
}

if ($PicturesGpu -and $Model -ne "qwen4_35b") { throw "-PicturesGpu is supported with Qwen4 vision only." }
if ($Ram -ne 96) {
    throw "The low-RAM engine is Linux-only. Native Windows setup supports the default 96 GB engine only."
}
if ($Ram -eq 64 -and $Model -eq "edge0") { throw "-Ram 64 is not supported with Edge0." }
if ($Coder -and $Model -eq "edge0") { throw "-Coder is not supported with Edge0." }
if ($CpuExperts -and ($Model -ne "q4_k_xl" -or $Ram -ne 96)) { throw "-CpuExperts is supported with q4_k_xl in the default RAM mode only." }
if ($Fast -and $Model -ne "q4_k_xl") { throw "-Fast is supported with q4_k_xl only." }
if ($Fast -and $RoutePrior -ne 0) { throw "-Fast sets FNX_ROUTE_PRIOR=1.0; do not also set -RoutePrior." }
if ($RoutePrior -lt 0 -or $RoutePrior -gt 1) { throw "-RoutePrior must be between 0 and 1." }
if ($Model -eq "qwen4_35b" -and ($PSBoundParameters.ContainsKey("Ram") -or $CpuExperts -or $Coder -or $Fast -or $RoutePrior -ne 0)) {
    throw "Qwen4 has one supported profile; do not override RAM, pictures, CPU experts, routing, coder, or fast settings."
}
if (-not $python) { throw "Python 3.10 or newer is required." }
if (-not $git) { throw "Git for Windows is required." }
if (-not $curl) { throw "curl.exe is required for resumable model downloads." }
$pyVersion = & $python -c "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required (found $pyVersion)." }

$exe = if ($Model -eq "qwen4_35b") {
    Join-Path $root "build-q35\split\strata-split-2.exe"
} else {
    Join-Path $root "build\split\strata-split-2.exe"
}
if (-not (Test-Path $exe)) {
    $buildHint = if ($Model -eq "qwen4_35b") { ".\build.ps1 -Model q35" } else { ".\build.ps1" }
    throw "No engine at $exe; build it first with $buildHint."
}
if (-not (Test-Path (Join-Path $llamaPath "gguf-py\gguf"))) {
    throw "No $llamaPath\gguf-py; run .\build.ps1 first to fetch the pinned llama.cpp checkout."
}
$cacheFile = if ($Model -eq "qwen4_35b") { Join-Path $root "build-q35\CMakeCache.txt" } else { Join-Path $root "build\CMakeCache.txt" }
if (Test-Path $cacheFile) {
    if (Select-String -LiteralPath $cacheFile -Quiet -Pattern '^STRATA_SPLIT_PF_JOB:[A-Z]*=64$') {
        Write-Info "note: this engine uses 64-row prompt jobs; a 96-row build reads long prompts faster."
    }
}

$modelFiles = switch ($Model) {
    "iq3_s" { @($modelDefinitions.iq3_s) }
    "q4_k_xl" { @($modelDefinitions.q4_k_xl) }
    "qwen4_35b" { if ($NoPictures) { @($modelDefinitions.qwen4_35b[0,1]) } else { @($modelDefinitions.qwen4_35b) } }
    "edge0" { @($edgeFiles) + @($modelDefinitions.iq3_s[1]) }
}
$requiredFiles = @($modelFiles)
Write-Info $(if ($Model -eq "qwen4_35b" -and -not $NoPictures) { "Windows setup: Qwen4 vision is enabled." } else { "Windows setup: picture encoding is disabled." })

$gpuList = Get-P100Selection
$memoryGiB = Get-MemoryGiB
if ($Model -eq "qwen4_35b") {
    if ($memoryGiB -lt 60) { Write-Info "WARNING: $memoryGiB GiB of RAM; Qwen4-35B-A3B's profile needs 64 GB (about 40 GiB once loaded)." }
    else { Write-Info "ok: $memoryGiB GiB of RAM" }
} elseif ($Ram -eq 96 -and $memoryGiB -lt 88) {
    Write-Info "WARNING: $memoryGiB GiB of RAM; this profile needs about 96 GB."
} else {
    Write-Info "ok: $memoryGiB GiB of RAM"
}

$missingBytes = [long]0
foreach ($file in $requiredFiles) {
    $path = Join-Path $modelsPath $file.Name
    $partial = "$path.part"
    $length = if (Test-Path $path) { (Get-Item $path).Length } elseif (Test-Path $partial) { (Get-Item $partial).Length } else { 0 }
    $missingBytes += [Math]::Max([long]0, [long]($file.Size - $length))
}
if ($Model -ne "qwen4_35b") {
    if (-not (Test-Path (Join-Path $prepPath "mtp-rt\experts.bin"))) { $missingBytes += 7GB }
    if (-not (Test-Path (Join-Path $prepPath "mtp-rt\experts-q4_0.bin"))) { $missingBytes += 2GB }
}
if ($missingBytes -gt 0) {
    foreach ($path in @($modelsPath, $prepPath)) {
        $free = Get-DriveFreeBytes $path
        if ($free -lt $missingBytes) { Write-Info "WARNING: about $(Format-GB $missingBytes) still to write, $(Format-GB $free) free on the drive containing $path." }
    }
}

$strataReady = Ensure-Strata
if (-not $Check -and $strataReady) {
    $actualCommit = (& $git -C $strataPath rev-parse HEAD).Trim()
    $ggmlChanges = & $git -C $strataPath status --porcelain -- ggml
    if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $strataCommit) { throw "$strataPath must be at the pinned Strata commit $strataCommit." }
    if ($ggmlChanges) { throw "$strataPath has local changes under ggml/; refusing to use modified headers." }
}

if (-not (Test-Path $modelsPath) -and -not $Check) { New-Item -ItemType Directory -Force -Path $modelsPath | Out-Null }
$verifiedPath = Join-Path $modelsPath ".verified"
foreach ($file in $requiredFiles) {
    $path = Join-Path $modelsPath $file.Name
    if ((Test-Path $path) -and (Get-Item $path).Length -eq $file.Size -and (Test-Verified $file)) {
        Write-Info "ok: $($file.Name)"
        continue
    }
    if ($Check) {
        if (Test-Path $path) { Write-Todo "check $path" } else { Write-Todo "download $($file.Name) ($(Format-GB $file.Size))" }
        continue
    }
    $parent = Split-Path -Parent $path
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    if (-not (Test-Path $path)) {
        $partial = "$path.part"
        Write-Info "downloading $($file.Name) ($(Format-GB $file.Size))"
        $curlArgs = @("--location", "--fail", "--retry", "5", "--retry-delay", "20", "--continue-at", "-", "--output", $partial)
        if ($hfToken) { $curlArgs += @("--header", "Authorization: Bearer $hfToken") }
        $curlArgs += $file.Url
        Invoke-Checked $curl $curlArgs
        if ((Get-Item $partial).Length -ne $file.Size) { throw "$partial has $((Get-Item $partial).Length) bytes, expected $($file.Size)." }
        $hash = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $file.Sha) { throw "$partial failed SHA-256 verification; remove it and run setup again." }
        Move-Item -LiteralPath $partial -Destination $path
    } else {
        if ((Get-Item $path).Length -ne $file.Size) { throw "$path has $((Get-Item $path).Length) bytes, expected $($file.Size)." }
        Write-Info "checking $($file.Name) (SHA-256)"
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $file.Sha) { throw "$path failed SHA-256 verification; remove it to download it again." }
    }
    Add-Verified $file $path
    Write-Info "ok: $($file.Name)"
}

$shard1 = $requiredFiles[0].Name
$tokenizerPath = Join-Path $prepPath "tokenizer"
$tokenizerPython = Join-Path $strataPath ".venv\Scripts\python.exe"
if ((Test-Path (Join-Path $tokenizerPath "vocab.json")) -and (Test-Path (Join-Path $tokenizerPath "chat_template.jinja"))) {
    Write-Info "ok: tokenizer at $tokenizerPath"
} elseif ($Check) {
    Write-Todo "tokenizer at $tokenizerPath"
} else {
    if (-not (Test-Path $tokenizerPython)) { throw "Strata's Python environment is missing; rerun setup after installing its requirements." }
    New-Item -ItemType Directory -Force -Path $prepPath | Out-Null
    Write-Info "creating tokenizer files"
    Invoke-StrataTool @("tools/strata_tokenizer.py", "--gguf", (Join-Path $modelsPath $shard1), "--out", $prepPath)
}

if ($Model -eq "qwen4_35b") {
    Write-Info "ok: MTP draft layer is in the model GGUF"
} elseif ((Test-Path (Join-Path $prepPath "mtp-rt\dense.bin")) -and (Test-Path (Join-Path $prepPath "mtp-rt\experts.bin"))) {
    Write-Info "ok: MTP draft layer at $(Join-Path $prepPath 'mtp-rt')"
} elseif ($Check) {
    Write-Todo "MTP draft layer at $(Join-Path $prepPath 'mtp-rt')"
} else {
    $mtpBf16 = Join-Path $prepPath "mtp-bf16"
    New-Item -ItemType Directory -Force -Path $mtpBf16 | Out-Null
    Write-Info "fetching and packing MTP draft tensors"
    Invoke-StrataTool @("tools/mtp_fetch.py", "inventory", "--out", $mtpBf16)
    Invoke-StrataTool @("tools/mtp_fetch.py", "fetch", "--out", $mtpBf16)
    Invoke-StrataTool @("tools/mtp_fetch.py", "verify", "--out", $mtpBf16)
    $mtpGguf = Join-Path $prepPath "mtp-q2_0.gguf"
    if (-not (Test-Path $mtpGguf)) {
        Invoke-StrataTool @("tools/mtp_pack.py", "--src", $mtpBf16, "--experts", "q2_0", "--out", "$mtpGguf.tmp")
        Move-Item -LiteralPath "$mtpGguf.tmp" -Destination $mtpGguf
    }
    $mtpTemp = Join-Path $prepPath "mtp-rt.tmp"
    if (Test-Path $mtpTemp) { Remove-Item -LiteralPath $mtpTemp -Recurse -Force }
    Invoke-StrataTool @("tools/mtp_rt.py", "--gguf", $mtpGguf, "--out", $mtpTemp)
    Move-Item -LiteralPath $mtpTemp -Destination (Join-Path $prepPath "mtp-rt")
    $q4Experts = Join-Path $prepPath "mtp-rt\experts-q4_0.bin"
    if (-not (Test-Path $q4Experts)) {
        Invoke-Checked $tokenizerPython @((Join-Path $root "scripts\mtp_q4.py"), $mtpBf16, $q4Experts) $strataPath
    }
}

if (Test-Path $profilePath) {
    if (-not $Check -and $Model -eq "qwen4_35b" -and -not $NoPictures) {
        $existingProfile = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
        $missingVision = -not $existingProfile.vision -or -not ("--vision" -in @($existingProfile.args))
        if ($missingVision) {
            Remove-Item -LiteralPath $profilePath -Force
            Write-Info "old text-only run config; regenerating it with Qwen4 vision"
        }
    }
}
if (Test-Path $profilePath) {
    Write-Info "ok: run config $profilePath (kept; remove it to regenerate)"
} elseif ($Check) {
    Write-Todo "run config $profilePath"
} else {
    $logPath = Join-Path $dataPath "logs"
    New-Item -ItemType Directory -Force -Path $logPath | Out-Null
    $mtp = if ($Model -eq "qwen4_35b") { "nextn" } else { Join-Path $prepPath "mtp-rt" }
    $profileArgs = @(
        (Join-Path $root "profile\fill_profile.py"),
        "--models", $modelsPath,
        "--mtp", $mtp,
        "--tokenizer", $tokenizerPath,
        "--logs", $logPath,
        "--model", $Model,
        "--route-prior", "$RoutePrior",
        "--ram", "$Ram",
        "--gpu", $gpuList,
        "--exe", $exe,
        "--out", $profilePath
    )
    if ($Coder) { $profileArgs += "--coder" }
    if ($Fast) { $profileArgs += "--fast" }
    if ($CpuExperts) { $profileArgs += "--cpu-experts" }
    if ($Model -eq "qwen4_35b" -and -not $NoPictures) {
        $visionExe = Join-Path $root "third_party\Strata-v0.2.28\build-vision\bin\strata-vision.exe"
        if (-not (Test-Path $visionExe)) {
            throw "No $visionExe; run .\build.ps1 -Model q35 to build the latest Strata vision encoder."
        }
        $profileArgs += @("--vision-exe", $visionExe)
        if ($PicturesGpu) { $profileArgs += "--pictures-gpu" }
    }
    Invoke-Checked $python $profileArgs $root
}

if ($Check) {
    Write-Info "$todoCount step(s) to do"
} else {
    Write-Info "done. Start with: .\run.ps1 `"$dataPath`""
}
