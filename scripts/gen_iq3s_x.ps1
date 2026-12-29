[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$GgmlDir,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath
)

$ErrorActionPreference = "Stop"
$vecdotPath = Join-Path $GgmlDir "ggml\src\ggml-cuda\vecdotq.cuh"
if (-not (Test-Path -LiteralPath $vecdotPath -PathType Leaf)) {
    throw "Missing ggml CUDA header: $vecdotPath"
}

$source = [IO.File]::ReadAllText($vecdotPath) -replace "`r`n", "`n"
$functionMatch = [regex]::Match(
    $source,
    "(?ms)^static __device__ __forceinline__ float vec_dot_iq3_s_q8_1\(.*?^\}"
)
if (-not $functionMatch.Success) {
    throw "Could not find vec_dot_iq3_s_q8_1 in $vecdotPath"
}

$function = $functionMatch.Value
$body = $function -replace "vec_dot_iq3_s_q8_1\(", "vec_dot_iq3_s_q8_1_x(" `
                   -replace "ggml_cuda_dp4a\(", "fnx_dp4a_xmad("
if ([regex]::Matches($function, "ggml_cuda_dp4a\(").Count -ne 2 -or
    [regex]::Matches($body, "fnx_dp4a_xmad\(").Count -ne 2) {
    throw "Expected exactly two ggml_cuda_dp4a calls in vec_dot_iq3_s_q8_1."
}

$content = @(
    "// iq3s_x.cuh: ggml's vec_dot_iq3_s_q8_1 (ggml-cuda/vecdotq.cuh) with its two ggml_cuda_dp4a calls a step in p100_compat.h's"
    "// xmad form (fnx_dp4a_xmad); nothing else differs (gen_iq3s_x.sh makes it from that file; idea 67, moe_x_patch.py). On sm_60"
    "// ggml_cuda_dp4a is the compiler's own from C. The same sums."
    $body
) -join "`n"
$content += "`n"

$outputFullPath = [IO.Path]::GetFullPath($OutputPath)
$outputDirectory = Split-Path -Parent $outputFullPath
if (-not (Test-Path -LiteralPath $outputDirectory -PathType Container)) {
    throw "Output directory does not exist: $outputDirectory"
}
[IO.File]::WriteAllText($outputFullPath, $content, [Text.UTF8Encoding]::new($false))

$lines = ($content -split "`n").Count - 1
Write-Host "iq3s_x.cuh: $lines lines, xmad 2, ggml 2, head 1"
