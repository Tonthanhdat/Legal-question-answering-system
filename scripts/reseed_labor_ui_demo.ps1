param(
    [switch]$IncludeVector
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

Write-Host "==> Khoi tao shared_uploads cho labor demo" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path ".\infra\shared_uploads\additional_sources" | Out-Null

Copy-Item ".\data_pipeline\fixtures\labor_seed\45_2019_QH14_333670.txt" ".\infra\shared_uploads\" -Force
Copy-Item ".\data_pipeline\fixtures\labor_seed\12_2022_ND_CP_479312.txt" ".\infra\shared_uploads\" -Force

Copy-Item ".\data_pipeline\fixtures\additional_sources\44_2016_ND-CP.txt" ".\infra\shared_uploads\additional_sources\" -Force
Copy-Item ".\data_pipeline\fixtures\additional_sources\07_2016_TT-BLDTBXH.txt" ".\infra\shared_uploads\additional_sources\" -Force
Copy-Item ".\data_pipeline\fixtures\additional_sources\88_2020_ND-CP.txt" ".\infra\shared_uploads\additional_sources\" -Force
Copy-Item ".\data_pipeline\fixtures\additional_sources\04_2015_TT-BLDTBXH.txt" ".\infra\shared_uploads\additional_sources\" -Force
Copy-Item ".\data_pipeline\fixtures\additional_sources\28_2021_TT-BLDTBXH.txt" ".\infra\shared_uploads\additional_sources\" -Force
Copy-Item ".\data_pipeline\fixtures\additional_sources\84_2015_QH13.txt" ".\infra\shared_uploads\additional_sources\" -Force

Copy-Item ".\data_pipeline\DuLieu_VBPL\labor_penalty_relations.json" ".\infra\shared_uploads\labor_penalty_relations.json" -Force

@'
[
  {
    "code": "44/2016/NĐ-CP",
    "title": "Quy định chi tiết một số điều của Luật an toàn, vệ sinh lao động về hoạt động kiểm định kỹ thuật an toàn lao động, huấn luyện an toàn, vệ sinh lao động và quan trắc môi trường lao động"
  },
  {
    "code": "07/2016/TT-BLĐTBXH",
    "title": "Quy định một số nội dung tổ chức thực hiện công tác an toàn, vệ sinh lao động đối với sở sở sản xuất, kinh doanh"
  },
  {
    "code": "88/2020/NĐ-CP",
    "title": "Quy định chi tiết và hướng dẫn thi hành một số điều của Luật An toàn, vệ sinh lao động về bảo hiểm tai nạn lao động, bệnh nghề nghiệp bắt buộc"
  },
  {
    "code": "04/2015/TT-BLĐTBXH",
    "title": "Hướng dẫn thực hiện chế độ bồi thường, trợ cấp và chi phí y tế của người sử dụng lao động đối với người lao động bị tai nạn lao động, bệnh nghề nghiệp"
  },
  {
    "code": "28/2021/TT-BLĐTBXH",
    "title": "Quy định chi tiết và hướng dẫn thi hành một số điều của Luật An toàn, vệ sinh lao động về chế độ đối với người lao động bị tai nạn lao động, bệnh nghề nghiệp."
  },
  {
    "code": "84/2015/QH13",
    "title": "An toàn, vệ sinh lao động"
  }
]
'@ | Set-Content ".\infra\shared_uploads\additional_sources\source_metadata.json" -Encoding UTF8

Write-Host "==> Dam bao service da len" -ForegroundColor Cyan
docker compose up -d mongodb neo4j minio redis backend worker | Out-Host
if ($IncludeVector) {
    docker compose --profile vector up -d qdrant | Out-Host
}

Write-Host "==> Ingest lai 8 van ban labor can thiet" -ForegroundColor Cyan
$files = @(
    "/app/shared_uploads/45_2019_QH14_333670.txt",
    "/app/shared_uploads/12_2022_ND_CP_479312.txt",
    "/app/shared_uploads/additional_sources/44_2016_ND-CP.txt",
    "/app/shared_uploads/additional_sources/07_2016_TT-BLDTBXH.txt",
    "/app/shared_uploads/additional_sources/88_2020_ND-CP.txt",
    "/app/shared_uploads/additional_sources/04_2015_TT-BLDTBXH.txt",
    "/app/shared_uploads/additional_sources/28_2021_TT-BLDTBXH.txt",
    "/app/shared_uploads/additional_sources/84_2015_QH13.txt"
)

foreach ($file in $files) {
    Write-Host "   -> $file" -ForegroundColor DarkCyan
    docker compose exec worker python data_pipeline/main_pipeline.py $file --law-type labor | Out-Host
}

Write-Host "==> Import lai PENALIZES high-confidence" -ForegroundColor Cyan
docker compose exec worker python -c "import json; from pathlib import Path; from data_pipeline.db_handlers import Neo4jHandler; payload=json.loads(Path('/app/shared_uploads/labor_penalty_relations.json').read_text(encoding='utf-8')); relations=payload.get('relations', []); rank={'low':1,'medium':2,'high':3}; selected=[r for r in relations if r.get('target_node') and rank.get(str(r.get('confidence') or 'low'), 0) >= rank['high']]; handler=Neo4jHandler(); handler.delete_all_penalizes_relations(); [handler.upsert_penalizes_relation(r) for r in selected]; handler.close(); print(json.dumps({'input_relation_count': len(relations), 'imported_relation_count': len(selected)}, ensure_ascii=False, indent=2))" | Out-Host

Write-Host "==> Snapshot graph hien tai" -ForegroundColor Cyan
docker compose exec worker python scripts/graph_stats.py 2>$null
if ($LASTEXITCODE -ne 0) {
    python .\scripts\graph_stats.py
}

Write-Host "==> Hoan tat bootstrap labor demo" -ForegroundColor Green
Write-Host "    Chay tiep: .\scripts\smoke_test_labor_ui_demo.ps1" -ForegroundColor Green
