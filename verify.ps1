param(
    [switch]$NoStart,
    [switch]$RunTests,
    [switch]$GenerateDocument
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot "scripts\handoff\common.ps1")

$projectRoot = Get-HandoffProjectRoot
Set-Location $projectRoot
Import-HandoffConfig
$script:Failures = [System.Collections.Generic.List[string]]::new()

function Add-VerificationFailure {
    param([Parameter(Mandatory = $true)][string]$Message)
    $script:Failures.Add($Message)
    Write-Host "[FAIL] $Message" -ForegroundColor Red
}

function Confirm-Path {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Path,
        [ValidateSet("Any", "Leaf", "Container")][string]$PathType = "Any"
    )

    $type = switch ($PathType) {
        "Leaf" { "Leaf" }
        "Container" { "Container" }
        default { "Any" }
    }
    $exists = if ($type -eq "Any") {
        Test-Path -LiteralPath $Path
    } else {
        Test-Path -LiteralPath $Path -PathType $type
    }
    if ($exists) {
        Write-Host "[ok] $Label"
    } else {
        Add-VerificationFailure "$Label is missing: $Path"
    }
}

Write-HandoffStep "Checking installed files"
Confirm-Path -Label "Python environment" -Path (Join-Path $projectRoot ".venv\Scripts\python.exe") -PathType Leaf
Confirm-Path -Label "Frontend production build" -Path (Join-Path $projectRoot "services\dialogue-service\frontend\dist\index.html") -PathType Leaf
Confirm-Path -Label "NER model configuration" -Path (Join-Path $env:NER_MODEL_PATH "config.json") -PathType Leaf
Confirm-Path -Label "NER model weights" -Path (Join-Path $env:NER_MODEL_PATH "model.safetensors") -PathType Leaf
Confirm-Path -Label "E5 model configuration" -Path (Join-Path $env:MATCHING_E5_MODEL_PATH "config.json") -PathType Leaf
Confirm-Path -Label "E5 model weights" -Path (Join-Path $env:MATCHING_E5_MODEL_PATH "model.safetensors") -PathType Leaf
Confirm-Path -Label "E5 sentence-transformer modules" -Path (Join-Path $env:MATCHING_E5_MODEL_PATH "modules.json") -PathType Leaf
Confirm-Path -Label "NLI model configuration" -Path (Join-Path $env:NLI_MODEL_PATH "config.json") -PathType Leaf
$nliWeights = @(@(
    (Join-Path $env:NLI_MODEL_PATH "model.safetensors"),
    (Join-Path $env:NLI_MODEL_PATH "pytorch_model.bin")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
if ($nliWeights.Count -gt 0) {
    Write-Host "[ok] NLI model weights"
} else {
    Add-VerificationFailure "NLI model weights are missing under $env:NLI_MODEL_PATH"
}
Confirm-Path -Label "Reviewed legal corpus" -Path (Join-Path $env:RAG_DATA_ROOT "legal") -PathType Container
Confirm-Path -Label "Contract corpus" -Path (Join-Path $env:RAG_DATA_ROOT "contrats") -PathType Container
Confirm-Path -Label "Generated document templates" -Path (Join-Path $env:RAG_DATA_ROOT "templates_ebf_rfp") -PathType Container

if (-not $NoStart) {
    Write-HandoffStep "Starting services for verification"
    & (Join-Path $projectRoot "start.ps1")
}

Write-HandoffStep "Checking service health"
foreach ($service in Get-HandoffServices) {
    try {
        $response = Invoke-HandoffJson -Method Get -Uri $service.HealthUrl -TimeoutSeconds 20
        Write-Host "[ok] $($service.Name) health"
    } catch {
        Add-VerificationFailure "$($service.Name) health failed: $($_.Exception.Message)"
    }
}

Write-HandoffStep "Running functional smoke checks"
try {
    $nerRequest = @{
        offre_id = "11111111-1111-4111-8111-111111111111"
        texte = "Une PME marocaine du secteur agroalimentaire recherche un partenaire de distribution certifie ISO 9001 dans la zone de Casablanca pour une collaboration de trois ans."
        source_type = "offre"
    }
    $nerResponse = Invoke-HandoffJson -Method Post -Uri "http://127.0.0.1:8001/api/nlp/ner" `
        -Body $nerRequest -TimeoutSeconds 600
    if ($nerResponse.statut -notin @("ok", "partial")) {
        throw "Unexpected NER status: $($nerResponse.statut)"
    }
    Write-Host "[ok] NER inference"
} catch {
    Add-VerificationFailure "NER inference failed: $($_.Exception.Message)"
}

try {
    $matchingRequest = @{
        offre_id = "11111111-1111-4111-8111-111111111111"
        entites = @{
            secteur = @(@{ valeur = "agroalimentaire"; score = 0.99 })
            nace = @()
            certif = @()
            zone = @()
            taille = @()
            partenaire = @(@{ valeur = "distribution"; score = 0.99 })
        }
    }
    $matchingResponse = Invoke-HandoffJson -Method Post -Uri "http://127.0.0.1:8002/api/matching" `
        -Body $matchingRequest -TimeoutSeconds 600
    if (@($matchingResponse.top_N).Count -lt 1) {
        throw "Matching returned no candidates."
    }
    Write-Host "[ok] Matching retrieval"
} catch {
    Add-VerificationFailure "Matching retrieval failed: $($_.Exception.Message)"
}

try {
    $ragRequest = @{ query = "clauses essentielles pour une expression de besoin"; doc_type = "ebf"; top_k = 1 }
    $ragResponse = Invoke-HandoffJson -Method Post -Uri "http://127.0.0.1:8003/api/rag/search" `
        -Body $ragRequest -TimeoutSeconds 600
    if (@($ragResponse.results).Count -lt 1) {
        throw "RAG search returned no chunks."
    }
    Write-Host "[ok] RAG hybrid retrieval"
} catch {
    Add-VerificationFailure "RAG retrieval failed: $($_.Exception.Message)"
}

try {
    $frontend = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/" -TimeoutSec 30
    if ($frontend.StatusCode -ne 200) {
        throw "HTTP $($frontend.StatusCode)"
    }
    Write-Host "[ok] Production frontend"
} catch {
    Add-VerificationFailure "Production frontend failed: $($_.Exception.Message)"
}

if ($env:LLM_PROVIDER -eq "ollama") {
    try {
        $ollamaTags = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 20
        $modelNames = @($ollamaTags.models | ForEach-Object { [string]$_.name })
        $configuredModel = [string]$env:LLM_MODEL
        $foundModel = $modelNames | Where-Object {
            $_ -eq $configuredModel -or $_ -eq "$configuredModel`:latest"
        }
        if (-not $foundModel) {
            throw "Configured model '$configuredModel' is not installed."
        }
        Write-Host "[ok] Ollama model $configuredModel"
    } catch {
        Add-VerificationFailure "Ollama check failed: $($_.Exception.Message)"
    }
}

if ($GenerateDocument) {
    Write-HandoffStep "Checking document generation and NLI validation"
    try {
        $generationRequest = @{
            doc_type = "nda"
            top_k = 1
            validate = $true
            context = @{
                entreprise_a = "Entreprise Demonstration A"
                entreprise_b = "Entreprise Demonstration B"
                description = "Evaluation d'un partenariat de distribution au Maroc."
            }
        }
        $generated = Invoke-HandoffJson -Method Post -Uri "http://127.0.0.1:8003/api/docgen/generate" `
            -Body $generationRequest -TimeoutSeconds 900
        if ([string]::IsNullOrWhiteSpace($generated.document) -or $generated.clauses_used -lt 1) {
            throw "Document generation returned no usable document or sources."
        }
        Write-Host "[ok] NDA generation with source retrieval and NLI validation"
    } catch {
        Add-VerificationFailure "Document generation failed: $($_.Exception.Message)"
    }
}

if ($RunTests) {
    Write-HandoffStep "Running automated tests"
    $pythonPath = Get-HandoffPython
    $testCommands = @(
        "tests\test_rag", "tests\test_matching", "tests\test_scoring", "tests\test_dialogue",
        "services\nlp-service\tests", "services\dialogue-service\tests"
    )
    foreach ($testTargets in $testCommands) {
        & $pythonPath -m pytest $testTargets -q
        if ($LASTEXITCODE -ne 0) {
            Add-VerificationFailure "pytest failed for: $($testTargets -join ', ')"
        }
    }
}

if ($script:Failures.Count -gt 0) {
    Write-Host "`nVerification failed with $($script:Failures.Count) issue(s):" -ForegroundColor Red
    foreach ($failure in $script:Failures) {
        Write-Host " - $failure"
    }
    exit 1
}

Write-Host "`nAll handoff checks passed. Open http://127.0.0.1:8000/" -ForegroundColor Green
