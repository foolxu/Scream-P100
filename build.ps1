param(
    [ValidateSet("fnx", "q35")]
    [string]$Model = "fnx",
    [string]$BuildDir,
    [string]$LlamaDir,
    [string]$StrataDir,
    [ValidateSet(64, 96)]
    [int]$PfJob = 96,
    [int]$Jobs = 8
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$commit = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
$repo = "https://github.com/ggml-org/llama.cpp.git"

function Invoke-Checked {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$File failed with exit code $LASTEXITCODE"
    }
}

function Initialize-MsvcEnvironment {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        return
    }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "MSVC was not found. Install Visual Studio 2022 C++ Build Tools, including the x64/x86 C++ build tools workload."
    }

    $vs = (& $vswhere -latest -products "*" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $vs) {
        throw "Visual Studio 2022 C++ build tools were not found. Install the x64/x86 C++ build tools workload."
    }

    $devcmd = Join-Path $vs "Common7\Tools\VsDevCmd.bat"
    if (-not (Test-Path $devcmd)) {
        throw "Visual Studio was found at $vs, but its VsDevCmd.bat is missing."
    }

    $environment = & $env:ComSpec /d /c ('call "' + $devcmd + '" -no_logo -arch=x64 -host_arch=x64 >nul && set')
    if ($LASTEXITCODE -ne 0) {
        throw "Could not initialize the Visual Studio x64 C++ build environment using $devcmd."
    }
    foreach ($line in $environment) {
        $separator = $line.IndexOf("=")
        if ($separator -gt 0) {
            [Environment]::SetEnvironmentVariable($line.Substring(0, $separator), $line.Substring($separator + 1), "Process")
        }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw "Visual Studio's x64 environment was initialized, but cl.exe is still unavailable. Repair the C++ build tools installation."
    }
    Write-Host "Initialized MSVC x64 tools from Visual Studio 2022 at $vs"
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
$git = Get-Command git -ErrorAction SilentlyContinue
$nvcc = if ($env:CUDA) { Join-Path $env:CUDA "bin\nvcc.exe" } else {
    (Get-Command nvcc -ErrorAction SilentlyContinue).Source
}
if (-not $cmake -or -not $git -or -not $nvcc -or -not (Test-Path $nvcc)) {
    throw "cmake, git and CUDA 12.x nvcc are required. Set CUDA to the toolkit folder if nvcc is not on PATH."
}
Initialize-MsvcEnvironment

$nvccInfo = & $nvcc --version
if ($LASTEXITCODE -ne 0 -or ($nvccInfo -join "`n") -notmatch "release 12\.") {
    throw "CUDA 12.x is required because CUDA 13 dropped sm_60 (Tesla P100)."
}
$cudaRoot = Split-Path -Parent (Split-Path -Parent $nvcc)
$llama = if ($LlamaDir) { $LlamaDir } else { Join-Path $root "third_party\llama.cpp" }
$llama = [IO.Path]::GetFullPath($llama)
$strata = if ($StrataDir) { $StrataDir } else { Join-Path $root "third_party\Strata-v0.2.28" }
$strata = [IO.Path]::GetFullPath($strata)
$build = if ($BuildDir) { $BuildDir } elseif ($Model -eq "q35") {
    Join-Path $root "build-q35"
} else {
    Join-Path $root "build"
}
$build = [IO.Path]::GetFullPath($build)

if (-not (Test-Path (Join-Path $llama ".git"))) {
    New-Item -ItemType Directory -Force -Path $llama | Out-Null
    Invoke-Checked $git.Source @("-C", $llama, "init", "-q")
    Invoke-Checked $git.Source @("-C", $llama, "remote", "add", "origin", $repo)
    Invoke-Checked $git.Source @("-C", $llama, "fetch", "-q", "--depth", "1", "origin", $commit)
    Invoke-Checked $git.Source @("-C", $llama, "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")
}
$actualCommit = (& $git.Source -C $llama rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $commit) {
    throw "$llama must be at the pinned llama.cpp commit $commit (found $actualCommit)."
}
$strataRepo = "https://github.com/Niko1221/Strata.git"
$strataCommit = "e654c31512de7dce66cd767c210ffb28d8e26fb9"
# The release tag resolves to this commit. Keep the checkout pinned to the vision-enabled server.
if (-not (Test-Path (Join-Path $strata ".git"))) {
    if (Test-Path $strata) {
        $existing = Get-ChildItem -LiteralPath $strata -Force -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($existing) { throw "$strata exists and is not an empty Strata checkout." }
    }
    New-Item -ItemType Directory -Force -Path $strata | Out-Null
    Invoke-Checked $git.Source @("-C", $strata, "init", "-q")
    Invoke-Checked $git.Source @("-C", $strata, "remote", "add", "origin", $strataRepo)
    Invoke-Checked $git.Source @("-C", $strata, "fetch", "-q", "--depth", "1", "origin", "v0.2.28")
    Invoke-Checked $git.Source @("-C", $strata, "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")
}
$actualStrataCommit = (& $git.Source -C $strata rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $actualStrataCommit -ne $strataCommit) {
    throw "$strata must be at Strata v0.2.28 commit $strataCommit (found $actualStrataCommit)."
}
$ggmlChanges = & $git.Source -C $llama status --porcelain -- ggml
if ($LASTEXITCODE -ne 0 -or $ggmlChanges) {
    throw "$llama has local changes under ggml/; refusing to build against modified headers."
}

$vecdot = Join-Path $llama "ggml\src\ggml-cuda\vecdotq.cuh"
if (-not (Test-Path $vecdot)) {
    throw "Missing pinned ggml CUDA header: $vecdot"
}
$source = [IO.File]::ReadAllText($vecdot) -replace "`r`n", "`n"
$function = [regex]::Match($source, "(?ms)^static __device__ __forceinline__ float vec_dot_iq3_s_q8_1\(.*?^\}")
if (-not $function.Success) {
    throw "Could not find vec_dot_iq3_s_q8_1 in $vecdot"
}
$body = $function.Value -replace "vec_dot_iq3_s_q8_1\(", "vec_dot_iq3_s_q8_1_x(" `
                         -replace "ggml_cuda_dp4a\(", "fnx_dp4a_xmad("
if ([regex]::Matches($function.Value, "ggml_cuda_dp4a\(").Count -ne 2 -or
    [regex]::Matches($body, "fnx_dp4a_xmad\(").Count -ne 2) {
    throw "The pinned vecdotq.cuh does not have the expected two dp4a calls."
}
$generated = @(
    "// iq3s_x.cuh: ggml's vec_dot_iq3_s_q8_1 (ggml-cuda/vecdotq.cuh) with its two ggml_cuda_dp4a calls a step in p100_compat.h's"
    "// xmad form (fnx_dp4a_xmad); nothing else differs (gen_iq3s_x.sh makes it from that file; idea 67, moe_x_patch.py). On sm_60"
    "// ggml_cuda_dp4a is the compiler's own from C. The same sums."
    $body
) -join "`n"
$generated += "`n"
$expected = [IO.File]::ReadAllText((Join-Path $root "engine\src\iq3s_x.cuh")) -replace "`r`n", "`n"
if ($expected -ne $generated) {
    throw "engine/src/iq3s_x.cuh differs from the version generated by the pinned ggml header."
}

Write-Host "Building $Model for sm_60 using CUDA 12 and MSVC..."
Invoke-Checked $cmake.Source @(
    "-S", $root, "-B", $build, "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CUDA_ARCHITECTURES=60", "-DSTRATA_SPLIT_ARCH=60", "-DSTRATA_SPLIT_CARDS=2",
    "-DSTRATA_SPLIT_PF_JOB=$PfJob", "-DSCREAM_MODEL=$Model", "-DSTRATA_GGML_DIR=$llama",
    "-DCUDAToolkit_ROOT=$cudaRoot"
)
Invoke-Checked $cmake.Source @("--build", $build, "--config", "Release", "--target", "strata-split-2", "--parallel", "$Jobs")

$visionSource = Join-Path $strata "terminal\tools\vision"
$visionBuild = Join-Path $strata "build-vision"
Invoke-Checked $cmake.Source @(
    "-S", $visionSource, "-B", $visionBuild, "-DCMAKE_BUILD_TYPE=Release",
    "-DSTRATA_VISION_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=60", "-DSTRATA_PORTABLE=OFF",
    "-DCUDAToolkit_ROOT=$cudaRoot"
)
Invoke-Checked $cmake.Source @("--build", $visionBuild, "--config", "Release", "--target", "strata-vision", "--parallel", "$Jobs")
$visionExe = Join-Path $visionBuild "bin\strata-vision.exe"
$visionReleaseExe = Join-Path $visionBuild "bin\Release\strata-vision.exe"
if (-not (Test-Path $visionExe) -and (Test-Path $visionReleaseExe)) {
    Copy-Item -LiteralPath $visionReleaseExe -Destination $visionExe -Force
}
if (-not (Test-Path $visionExe)) {
    throw "Build finished without producing $visionExe"
}
Write-Host "Built $visionExe"

$exe = Join-Path $build "split\strata-split-2.exe"
if (-not (Test-Path $exe)) {
    throw "Build finished without producing $exe"
}
$dumpbin = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
if (-not $dumpbin) {
    throw "dumpbin.exe is required to verify the engine has no CUDA peer-access imports."
}
$imports = & $dumpbin.Source /imports $exe
if ($LASTEXITCODE -ne 0) {
    throw "dumpbin failed to inspect $exe"
}
if (($imports -join "`n") -match "(?i)peer") {
    throw "$exe imports a peer-access function; this host-ring build must not use CUDA peer access."
}
Get-FileHash -Algorithm SHA256 $exe | Format-List
Write-Host "Built $exe"
