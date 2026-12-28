param(
    [switch]$Restart,
    [int]$ReadyTimeoutSeconds = 600
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot "scripts\handoff\common.ps1")

$projectRoot = Get-HandoffProjectRoot
Set-Location $projectRoot
Import-HandoffConfig

$runtimeRoot = Get-HandoffRuntimeRoot
$pidRoot = Join-Path $runtimeRoot "pids"
$logRoot = Join-Path $runtimeRoot "logs"
$stateRoot = Join-Path $runtimeRoot "state"
foreach ($directory in @($runtimeRoot, $pidRoot, $logRoot, $stateRoot)) {
    $null = New-Item -ItemType Directory -Path $directory -Force
}

if ($Restart) {
    & (Join-Path $projectRoot "stop.ps1")
}

$pythonPath = Get-HandoffPython
$script:ServicesToReconcile = [System.Collections.Generic.HashSet[string]]::new(
    [System.StringComparer]::OrdinalIgnoreCase
)

function Start-OllamaForHandoff {
    if ($env:LLM_PROVIDER -ne "ollama") {
        return
    }
    if (Test-HandoffHttp -Uri "http://127.0.0.1:11434/api/tags") {
        Write-Host "[ready] ollama"
        return
    }

    $ollamaCommand = Get-Command "ollama" -ErrorAction SilentlyContinue
    if ($null -eq $ollamaCommand) {
        Write-Warning "Ollama is not installed. The APIs will start, but document generation needs Ollama or another configured provider."
        return
    }

    $stdoutPath = Join-Path $logRoot "ollama.out.log"
    $stderrPath = Join-Path $logRoot "ollama.err.log"
    $process = Start-Process -FilePath $ollamaCommand.Source -ArgumentList @("serve") `
        -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    $pidPath = Join-Path $pidRoot "ollama.pid"
    Set-Content -LiteralPath $pidPath -Value $process.Id -Encoding ascii

    try {
        Wait-HandoffHttp -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSeconds 45 -ServiceName "Ollama"
        $listenerProcessId = Set-HandoffManagedListenerPid -ServiceName "Ollama" -Port 11434 `
            -PidPath $pidPath
        Write-Host "[started] ollama (PID $listenerProcessId)"
    } catch {
        Write-Warning $_.Exception.Message
    }
}

function Start-ApiForHandoff {
    param([Parameter(Mandatory = $true)][pscustomobject]$Service)

    if (Test-HandoffHttp -Uri $Service.HealthUrl) {
        Write-Host "[ready] $($Service.Name) on port $($Service.Port)"
        return
    }

    $pidPath = Join-Path $pidRoot "$($Service.Name).pid"
    if (Test-Path -LiteralPath $pidPath) {
        $previousPid = [int](Get-Content -LiteralPath $pidPath -Raw)
        if (Get-Process -Id $previousPid -ErrorAction SilentlyContinue) {
            Write-Host "[waiting] $($Service.Name) process $previousPid"
            $null = $script:ServicesToReconcile.Add($Service.Name)
            return
        }
        Remove-Item -LiteralPath $pidPath -Force
    }

    $stdoutPath = Join-Path $logRoot "$($Service.Name).out.log"
    $stderrPath = Join-Path $logRoot "$($Service.Name).err.log"
    $arguments = @(
        "-m", "uvicorn", "main:app",
        "--app-dir", $Service.AppDir,
        "--host", "127.0.0.1",
        "--port", [string]$Service.Port,
        "--no-access-log"
    )
    $process = Start-Process -FilePath $pythonPath -ArgumentList $arguments `
        -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    Set-Content -LiteralPath $pidPath -Value $process.Id -Encoding ascii
    $null = $script:ServicesToReconcile.Add($Service.Name)
    Write-Host "[starting] $($Service.Name) (launcher PID $($process.Id), port $($Service.Port))"
}

Write-HandoffStep "Starting local services"
Start-OllamaForHandoff
$services = Get-HandoffServices
foreach ($service in $services) {
    Start-ApiForHandoff -Service $service
}

Write-HandoffStep "Waiting for service health checks"
foreach ($service in $services) {
    try {
        Wait-HandoffHttp -Uri $service.HealthUrl -TimeoutSeconds $ReadyTimeoutSeconds `
            -ServiceName $service.Name
        if ($script:ServicesToReconcile.Contains($service.Name)) {
            $pidPath = Join-Path $pidRoot "$($service.Name).pid"
            $listenerProcessId = Set-HandoffManagedListenerPid -ServiceName $service.Name `
                -Port $service.Port -PidPath $pidPath
            Write-Host "[managed] $($service.Name) listener PID $listenerProcessId"
        }
        Write-Host "[healthy] $($service.Name)"
    } catch {
        $errorLog = Join-Path $logRoot "$($service.Name).err.log"
        if (Test-Path -LiteralPath $errorLog) {
            Write-Host "Last error log lines for $($service.Name):" -ForegroundColor Yellow
            Get-Content -LiteralPath $errorLog -Tail 30
        }
        throw
    }
}

Write-Host "`nPartenariat Intelligent is running at http://127.0.0.1:8000/" -ForegroundColor Green
Write-Host "Logs: $logRoot"
