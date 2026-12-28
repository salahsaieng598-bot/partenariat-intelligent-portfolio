# Runtime configuration for a local Windows deployment.
# setup.ps1 creates config.local.ps1 with a stable authentication secret.

$projectRoot = $PSScriptRoot
$runtimeRoot = if ($env:PARTENARIAT_RUNTIME_ROOT) {
    [System.IO.Path]::GetFullPath($env:PARTENARIAT_RUNTIME_ROOT)
} else {
    Join-Path $projectRoot ".runtime"
}
$stateRoot = Join-Path $runtimeRoot "state"
$modelRoot = Join-Path $runtimeRoot "models"

$env:PARTENARIAT_RUNTIME_ROOT = $runtimeRoot
$env:HF_HOME = Join-Path $runtimeRoot "huggingface"
$env:HF_LOCAL_FILES_ONLY = "1"
$env:TOKENIZERS_PARALLELISM = "false"

# Local text generation. setup.ps1 checks that this Ollama model is available.
$env:LLM_PROVIDER = "ollama"
$env:LLM_MODEL = "mistral"
$env:DIALOGUE_LLM_PROVIDER = "ollama"
$env:DIALOGUE_LLM_MODEL = "mistral"
$env:DIALOGUE_OLLAMA_MODEL = "mistral"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"

# Required local model artifacts installed from the runtime release assets.
$env:NER_MODEL_PATH = Join-Path $projectRoot "services/nlp-service/models/camembert-ner-ft"
$env:MATCHING_E5_MODEL_PATH = Join-Path $modelRoot "multilingual-e5-base"
$env:RAG_E5_MODEL_PATH = $env:MATCHING_E5_MODEL_PATH
$env:RAG_EMBEDDING_BATCH_SIZE = "8"
$env:NLI_MODEL_PATH = Join-Path $modelRoot "nli-MiniLM2-L6-H768"

# Persistent local state. These paths are ignored by Git.
$env:MATCHING_PROFILE_SOURCE = "json"
$env:MATCHING_CHROMA_PATH = Join-Path $stateRoot "matching_chroma_db"
$env:RAG_CHROMA_PATH = Join-Path $stateRoot "rag_chroma_db"
$env:RAG_DATA_ROOT = Join-Path $projectRoot "data/rag"
$env:DIALOGUE_SQLITE_PATH = Join-Path $stateRoot "dialogue_state.sqlite3"
$env:DIALOGUE_SUBMISSION_ATTACHMENT_ROOT = Join-Path $stateRoot "submission_attachments"

# Local service URLs used by the Dialogue orchestrator.
$env:DIALOGUE_NER_BASE_URL = "http://127.0.0.1:8001"
$env:DIALOGUE_MATCHING_BASE_URL = "http://127.0.0.1:8002"
$env:DIALOGUE_DOCGEN_BASE_URL = "http://127.0.0.1:8003"
$env:DIALOGUE_SCORING_BASE_URL = "http://127.0.0.1:8004"

# Experimental layers remain opt-in for the company handoff.
$env:DIALOGUE_BASS_SHADOW_ENABLED = "false"
$env:SUBMISSION_ANOMALY_MODE = "off"
$env:MATCHING_C4_MODE = "off"
$env:RAG_SKIP_STARTUP_WARMUP = "1"

# This fallback is suitable only for an isolated local terminal. setup.ps1 writes
# a stable value into config.local.ps1 so sessions survive service restarts.
if (-not $env:DIALOGUE_AUTH_SECRET) {
    $env:DIALOGUE_AUTH_SECRET = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
}
