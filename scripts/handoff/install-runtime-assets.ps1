param(
    [string]$RuntimePackagesPath = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot "common.ps1")

$projectRoot = Get-HandoffProjectRoot

if (-not $RuntimePackagesPath) {
    $candidates = @(
        (Join-Path $projectRoot "runtime-packages"),
        (Join-Path (Split-Path $projectRoot -Parent) "runtime-packages")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $candidate "RUNTIME_MANIFEST.json")) {
            $RuntimePackagesPath = $candidate
            break
        }
    }
}

if (-not $RuntimePackagesPath) {
    throw "Runtime packages were not found. Put the release assets in a runtime-packages folder."
}

$RuntimePackagesPath = [System.IO.Path]::GetFullPath($RuntimePackagesPath)
$manifestPath = Join-Path $RuntimePackagesPath "RUNTIME_MANIFEST.json"
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Runtime manifest not found: $manifestPath"
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.schema_version -ne "partenariat-intelligent-runtime-v1") {
    throw "Unsupported runtime manifest schema: $($manifest.schema_version)"
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$projectRootWithSeparator = $projectRoot.TrimEnd("\", "/") + [System.IO.Path]::DirectorySeparatorChar

foreach ($package in @($manifest.packages)) {
    $verificationPaths = @($package.verification_paths)
    $alreadyInstalled = $verificationPaths.Count -gt 0
    foreach ($relativePath in $verificationPaths) {
        if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $relativePath))) {
            $alreadyInstalled = $false
            break
        }
    }

    if ($alreadyInstalled -and -not $Force) {
        Write-Host "[installed] $($package.name)"
        continue
    }

    $archivePath = Join-Path $RuntimePackagesPath $package.file
    if (-not (Test-Path -LiteralPath $archivePath -PathType Leaf)) {
        if ([bool]$package.required) {
            throw "Required runtime asset is missing: $archivePath"
        }
        Write-Warning "Optional runtime asset is missing: $archivePath"
        continue
    }

    Write-Host "[verify] $($package.file)"
    $actualHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $expectedHash = ([string]$package.sha256).ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw "SHA-256 mismatch for $archivePath. Expected $expectedHash, received $actualHash."
    }

    $archive = [System.IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        foreach ($entry in $archive.Entries) {
            if (-not $entry.FullName) {
                continue
            }
            $relativeEntry = $entry.FullName.Replace("/", [System.IO.Path]::DirectorySeparatorChar)
            $targetPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $relativeEntry))
            if ($targetPath -ne $projectRoot -and -not $targetPath.StartsWith(
                $projectRootWithSeparator,
                [System.StringComparison]::OrdinalIgnoreCase
            )) {
                throw "Unsafe path in runtime archive $archivePath`: $($entry.FullName)"
            }
        }
    } finally {
        $archive.Dispose()
    }

    Write-Host "[extract] $($package.name)"
    Expand-Archive -LiteralPath $archivePath -DestinationPath $projectRoot -Force

    foreach ($relativePath in $verificationPaths) {
        $installedPath = Join-Path $projectRoot $relativePath
        if (-not (Test-Path -LiteralPath $installedPath)) {
            throw "Runtime package $($package.name) did not install expected path: $installedPath"
        }
    }
}

Write-Host "Runtime assets are installed and verified." -ForegroundColor Green
