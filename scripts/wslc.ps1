<#
.SYNOPSIS
    Helper wrapper for building and running `reflex-flow` inside a `wslc` GPU container.
.EXAMPLE
    .\scripts\wslc.ps1 build
    .\scripts\wslc.ps1 doctor
    .\scripts\wslc.ps1 test
    .\scripts\wslc.ps1 run eval --config configs/benchmarks/pusht_diffusion.yaml --mode fast
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Action = "help",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ImageTag = if ($env:REFLEX_FLOW_IMAGE) { $env:REFLEX_FLOW_IMAGE } else { "reflex-flow:latest" }

function Invoke-WslcRun {
    param(
        [string]$Entrypoint = "",
        [string[]]$CmdArgs = @()
    )
    $argsList = @("run", "--rm", "--gpus", "all", "-v", "${RepoRoot}:/workspace", "-w", "/workspace")
    if ($Entrypoint) {
        $argsList += @("--entrypoint", $Entrypoint)
    }
    $argsList += $ImageTag
    if ($CmdArgs) {
        $argsList += $CmdArgs
    }
    & wslc @argsList
    exit $LASTEXITCODE
}

switch ($Action.ToLowerInvariant()) {
    "build" {
        & wslc build -t $ImageTag -f (Join-Path $RepoRoot "Containerfile") $RepoRoot @Rest
        exit $LASTEXITCODE
    }
    "doctor" {
        Invoke-WslcRun -CmdArgs @("doctor")
    }
    "provenance" {
        Invoke-WslcRun -CmdArgs @("provenance")
    }
    "test" {
        $pytestArgs = if ($Rest -and $Rest.Count -gt 0) { @("-v") + $Rest } else { @("-v") }
        Invoke-WslcRun -Entrypoint "pytest" -CmdArgs $pytestArgs
    }
    "lint" {
        Invoke-WslcRun -Entrypoint "ruff" -CmdArgs @("check", "src", "scripts", "tests")
    }
    "shell" {
        & wslc run --rm -it --gpus all -v "${RepoRoot}:/workspace" -w /workspace --entrypoint bash $ImageTag
        exit $LASTEXITCODE
    }
    "run" {
        Invoke-WslcRun -CmdArgs $Rest
    }
    default {
        Write-Host "Usage: .\scripts\wslc.ps1 <build|doctor|provenance|test|lint|shell|run> [args...]"
        exit 0
    }
}
