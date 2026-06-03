param(
    [switch]$IncludeVector,
    [switch]$SkipSmokeTest,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

Write-Step "Ha service va xoa volume/orphan"
docker compose --profile ui --profile vector down -v --remove-orphans | Out-Host

Write-Step "Xoa sach data local"
$cleanupTargets = @(
    ".\infra\data\mongodb\*",
    ".\infra\data\neo4j\data\*",
    ".\infra\data\minio\*",
    ".\infra\data\qdrant\*",
    ".\infra\shared_uploads\*"
)
foreach ($target in $cleanupTargets) {
    Remove-Item -Recurse -Force $target -ErrorAction SilentlyContinue
}

Write-Step "Tao lai thu muc rong"
$directories = @(
    ".\infra\data\mongodb",
    ".\infra\data\neo4j\data",
    ".\infra\data\minio",
    ".\infra\data\qdrant",
    ".\infra\shared_uploads",
    ".\infra\shared_uploads\additional_sources"
)
foreach ($directory in $directories) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

Write-Step "Dung backend services"
docker compose up -d --build mongodb neo4j minio redis backend worker | Out-Host

if (-not $SkipFrontend) {
    Write-Step "Dung frontend UI"
    docker compose --profile ui up -d --build frontend | Out-Host
}

if ($IncludeVector) {
    Write-Step "Dung vector service"
    docker compose --profile vector up -d qdrant | Out-Host
}

Write-Step "Reseed labor demo"
if ($IncludeVector) {
    & ".\scripts\reseed_labor_ui_demo.ps1" -IncludeVector
} else {
    & ".\scripts\reseed_labor_ui_demo.ps1"
}

if (-not $SkipSmokeTest) {
    Write-Step "Chay smoke test"
    if ($SkipFrontend) {
        & ".\scripts\smoke_test_labor_ui_demo.ps1" -SkipFrontend
    } else {
        & ".\scripts\smoke_test_labor_ui_demo.ps1"
    }
}

Write-Host "==> Hoan tat full bootstrap labor demo" -ForegroundColor Green
if (-not $SkipFrontend) {
    Write-Host "    Frontend: http://localhost:8501" -ForegroundColor Green
}
Write-Host "    Backend:  http://localhost:8000/health" -ForegroundColor Green
Write-Host "    Neo4j:    http://localhost:7474" -ForegroundColor Green
