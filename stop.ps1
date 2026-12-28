param([switch]$KeepOllama)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot "scripts\handoff\common.ps1")

Import-HandoffConfig
$pidRoot = Join-Path (Get-HandoffRuntimeRoot) "pids"
if (-not (Test-Path -LiteralPath $pidRoot -PathType Container)) {
    Write-Host "No managed service processes are recorded."
    exit 0
}

$servicesByName = @{}
foreach ($service in (Get-HandoffServices)) {
    $servicesByName[$service.Name] = $service
}

$names = @("dialogue", "scoring", "rag", "matching", "nlp")
if (-not $KeepOllama) {
    $names += "ollama"
}

foreach ($name in $names) {
    $pidPath = Join-Path $pidRoot "$name.pid"
    if (-not (Test-Path -LiteralPath $pidPath -PathType Leaf)) {
        continue
    }

    $rawPid = (Get-Content -LiteralPath $pidPath -Raw).Trim()
    $recordedProcessId = 0
    if ([int]::TryParse($rawPid, [ref]$recordedProcessId)) {
        $port = if ($name -eq "ollama") { 11434 } else { $servicesByName[$name].Port }
        $listenerProcessId = Get-HandoffListeningProcessId -Port $port
        $processIdToStop = if ($null -ne $listenerProcessId) {
            if ($listenerProcessId -ne $recordedProcessId) {
                Write-Host "[reconciled] $name PID $recordedProcessId -> listener PID $listenerProcessId"
            }
            $listenerProcessId
        } else {
            $recordedProcessId
        }

        $process = Get-Process -Id $processIdToStop -ErrorAction SilentlyContinue
        if ($null -ne $process) {
            $isManaged = if ($name -eq "ollama") {
                $processIdToStop -eq $recordedProcessId -and $process.ProcessName -eq "ollama"
            } else {
                Test-HandoffServiceProcess -ProcessId $processIdToStop -Port $port
            }
            if (-not $isManaged) {
                Write-Warning "Skipping $name PID ${processIdToStop}: it does not belong to this delivery."
                continue
            }
            if ($name -ne "ollama") {
                $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $processIdToStop" `
                    -ErrorAction SilentlyContinue)
                foreach ($child in $children) {
                    if (Test-HandoffServiceProcess -ProcessId $child.ProcessId -Port $port) {
                        Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue
                    }
                }
            }
            Stop-Process -Id $processIdToStop -Force -ErrorAction SilentlyContinue
            Write-Host "[stopped] $name (PID $processIdToStop)"
        }
    }
    Remove-Item -LiteralPath $pidPath -Force
}

Write-Host "Managed Partenariat Intelligent services are stopped." -ForegroundColor Green
