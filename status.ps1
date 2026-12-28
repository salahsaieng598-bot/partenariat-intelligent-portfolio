$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot "scripts\handoff\common.ps1")

Import-HandoffConfig
foreach ($service in Get-HandoffServices) {
    $status = if (Test-HandoffHttp -Uri $service.HealthUrl) { "healthy" } else { "stopped/unhealthy" }
    [pscustomobject]@{
        Service = $service.Name
        Port = $service.Port
        Status = $status
        URL = $service.HealthUrl
    }
}

if ($env:LLM_PROVIDER -eq "ollama") {
    $ollamaStatus = if (Test-HandoffHttp -Uri "http://127.0.0.1:11434/api/tags") {
        "healthy"
    } else {
        "stopped/unhealthy"
    }
    [pscustomobject]@{
        Service = "ollama"
        Port = 11434
        Status = $ollamaStatus
        URL = "http://127.0.0.1:11434/api/tags"
    }
}
