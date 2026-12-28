Set-StrictMode -Version Latest

$script:HandoffProjectRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..\..")
)

function Get-HandoffProjectRoot {
    return $script:HandoffProjectRoot
}

function Write-HandoffStep {
    param([Parameter(Mandatory = $true)][string]$Message)

    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Import-HandoffConfig {
    $projectRoot = Get-HandoffProjectRoot
    $localConfig = Join-Path $projectRoot "config.local.ps1"
    $exampleConfig = Join-Path $projectRoot "config.example.ps1"

    if (Test-Path -LiteralPath $localConfig) {
        . $localConfig
        return
    }
    if (-not (Test-Path -LiteralPath $exampleConfig)) {
        throw "Configuration file not found: $exampleConfig"
    }

    Write-Warning "config.local.ps1 is missing; using the example configuration for this process."
    . $exampleConfig
}

function Get-HandoffPython {
    $pythonPath = Join-Path (Get-HandoffProjectRoot) ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
        throw "Python environment not found. Run .\setup.ps1 first."
    }
    return $pythonPath
}

function Get-HandoffRuntimeRoot {
    if ($env:PARTENARIAT_RUNTIME_ROOT) {
        return [System.IO.Path]::GetFullPath($env:PARTENARIAT_RUNTIME_ROOT)
    }
    return Join-Path (Get-HandoffProjectRoot) ".runtime"
}

function Get-HandoffServices {
    return @(
        [pscustomobject]@{
            Name = "nlp"
            Port = 8001
            AppDir = "services/nlp-service"
            HealthUrl = "http://127.0.0.1:8001/health"
        },
        [pscustomobject]@{
            Name = "matching"
            Port = 8002
            AppDir = "services/matching-service"
            HealthUrl = "http://127.0.0.1:8002/health"
        },
        [pscustomobject]@{
            Name = "rag"
            Port = 8003
            AppDir = "."
            HealthUrl = "http://127.0.0.1:8003/"
        },
        [pscustomobject]@{
            Name = "scoring"
            Port = 8004
            AppDir = "services/scoring-service"
            HealthUrl = "http://127.0.0.1:8004/health"
        },
        [pscustomobject]@{
            Name = "dialogue"
            Port = 8000
            AppDir = "services/dialogue-service"
            HealthUrl = "http://127.0.0.1:8000/health"
        }
    )
}

function Get-HandoffListeningProcessId {
    <#
    .SYNOPSIS
    Returns the process ID that owns a TCP listening port.
    #>
    param([Parameter(Mandatory = $true)][ValidateRange(1, 65535)][int]$Port)

    $processIds = @()
    if ($null -ne (Get-Command "Get-NetTCPConnection" -ErrorAction SilentlyContinue)) {
        $processIds = @(
            Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty OwningProcess -Unique
        )
    }

    if ($processIds.Count -eq 0) {
        $netstatPath = Join-Path $env:SystemRoot "System32\netstat.exe"
        if (Test-Path -LiteralPath $netstatPath -PathType Leaf) {
            $escapedPort = [regex]::Escape([string]$Port)
            $processIds = @(
                & $netstatPath -ano -p TCP 2>$null |
                    ForEach-Object {
                        if ($_ -match "^\s*TCP\s+\S+:$escapedPort\s+\S+\s+LISTENING\s+(\d+)\s*$") {
                            [int]$Matches[1]
                        }
                    } |
                    Select-Object -Unique
            )
        }
    }

    if ($processIds.Count -gt 1) {
        throw "More than one process is listening on TCP port ${Port}: $($processIds -join ', ')."
    }
    if ($processIds.Count -eq 0) {
        return $null
    }
    return [int]$processIds[0]
}

function Set-HandoffManagedListenerPid {
    <#
    .SYNOPSIS
    Records the real listener PID after a managed service becomes healthy.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$ServiceName,
        [Parameter(Mandatory = $true)][ValidateRange(1, 65535)][int]$Port,
        [Parameter(Mandatory = $true)][string]$PidPath
    )

    $listenerProcessId = Get-HandoffListeningProcessId -Port $Port
    if ($null -eq $listenerProcessId) {
        throw "$ServiceName is healthy, but no process is listening on TCP port $Port."
    }
    if ($null -eq (Get-Process -Id $listenerProcessId -ErrorAction SilentlyContinue)) {
        throw "$ServiceName listener process $listenerProcessId exited before it could be recorded."
    }

    Set-Content -LiteralPath $PidPath -Value $listenerProcessId -Encoding ascii
    return $listenerProcessId
}

function Test-HandoffServiceProcess {
    <# Verify that a PID belongs to this checkout and the expected API port. #>
    param(
        [Parameter(Mandatory = $true)][int]$ProcessId,
        [Parameter(Mandatory = $true)][int]$Port
    )

    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" `
        -ErrorAction SilentlyContinue
    if ($null -eq $processInfo -or -not $processInfo.CommandLine) {
        return $false
    }
    $commandLine = [string]$processInfo.CommandLine
    $pythonPath = Get-HandoffPython
    return ($commandLine.IndexOf($pythonPath, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 `
        -and $commandLine -match "\s-m\s+uvicorn\s" `
        -and $commandLine -match "--port\s+$Port(?:\s|$)")
}

function Test-HandoffHttp {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [int]$TimeoutSeconds = 4
    )

    try {
        $null = Invoke-RestMethod -Method Get -Uri $Uri -TimeoutSec $TimeoutSeconds
        return $true
    } catch {
        return $false
    }
}

function Wait-HandoffHttp {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [int]$TimeoutSeconds = 180,
        [string]$ServiceName = "service"
    )

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        if (Test-HandoffHttp -Uri $Uri) {
            return
        }
        Start-Sleep -Seconds 2
    } while ([DateTime]::UtcNow -lt $deadline)

    throw "$ServiceName did not become ready at $Uri within $TimeoutSeconds seconds."
}

function Invoke-HandoffJson {
    param(
        [Parameter(Mandatory = $true)][ValidateSet("Get", "Post")][string]$Method,
        [Parameter(Mandatory = $true)][string]$Uri,
        [object]$Body,
        [int]$TimeoutSeconds = 300
    )

    if ($Method -eq "Get") {
        return Invoke-RestMethod -Method Get -Uri $Uri -TimeoutSec $TimeoutSeconds
    }

    $jsonBody = if ($null -eq $Body) { "{}" } else { $Body | ConvertTo-Json -Depth 20 }
    return Invoke-RestMethod -Method Post -Uri $Uri -ContentType "application/json" `
        -Body $jsonBody -TimeoutSec $TimeoutSeconds
}
