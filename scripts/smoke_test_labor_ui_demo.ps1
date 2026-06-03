param(
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"

Write-Host "==> Service health" -ForegroundColor Cyan
Invoke-RestMethod "http://localhost:8000/health" | Format-Table -AutoSize

if (-not $SkipFrontend) {
    Write-Host "==> Frontend HTTP check" -ForegroundColor Cyan
    Invoke-WebRequest "http://localhost:8501" -UseBasicParsing | Select-Object StatusCode | Format-Table -AutoSize
}

Write-Host "==> Neo4j HTTP check" -ForegroundColor Cyan
Invoke-WebRequest "http://localhost:7474" -UseBasicParsing | Select-Object StatusCode | Format-Table -AutoSize

Write-Host "==> Search smoke test" -ForegroundColor Cyan
$search = Invoke-RestMethod "http://localhost:8000/api/v1/search/documents?q=84%2F2015%2FQH13&law_type=labor&limit=5"
$search | ConvertTo-Json -Depth 6

Write-Host "==> Document detail smoke test" -ForegroundColor Cyan
$detail = Invoke-RestMethod "http://localhost:8000/api/v1/ingestion/documents/DOC_84_2015_QH13/detail"
$detail | ConvertTo-Json -Depth 6

Write-Host "==> RAG regression smoke test" -ForegroundColor Cyan
$body = @{
    query = "Nguoi su dung lao dong khong so cuu, cap cuu nguoi lao dong bi tai nan lao dong thi bi xu phat nhu the nao?"
    law_type = "labor"
    top_k = 8
    synthesize = $true
    include_debug = $true
} | ConvertTo-Json

$rag = Invoke-RestMethod `
    -Method Post `
    -Uri "http://localhost:8000/api/v1/rag/query" `
    -ContentType "application/json" `
    -Body $body

$rag | ConvertTo-Json -Depth 8

Write-Host "==> Ket qua mong doi" -ForegroundColor Cyan
Write-Host "    - search.total > 0" -ForegroundColor DarkCyan
Write-Host "    - detail.doc_id = DOC_84_2015_QH13" -ForegroundColor DarkCyan
Write-Host "    - RAG top penalty phai map Dieu 23 -> Dieu 38" -ForegroundColor DarkCyan
