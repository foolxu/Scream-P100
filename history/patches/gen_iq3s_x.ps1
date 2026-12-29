[CmdletBinding()]
param(
    [string]$GgmlDir = (Join-Path $PSScriptRoot "..\..\third_party\llama.cpp")
)

$ErrorActionPreference = "Stop"
$generator = Join-Path $PSScriptRoot "..\..\scripts\gen_iq3s_x.ps1"
$outputPath = Join-Path $PSScriptRoot "iq3s_x.cuh"
& $generator -GgmlDir ([IO.Path]::GetFullPath($GgmlDir)) -OutputPath $outputPath
