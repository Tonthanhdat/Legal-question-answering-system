# Legal System QA — Hỏi đáp pháp luật Việt Nam có dẫn nguồn

Legal System QA hỗ trợ tìm kiếm văn bản pháp luật, hỏi đáp dựa trên văn bản và quản lý quá trình đưa tài liệu mới vào kho. Câu trả lời kèm căn cứ để người dùng mở lại nguồn. Dự án cũng có nhánh nghiên cứu để so sánh BM25, dense/hybrid retrieval, mở rộng đồ thị và rerank.

> Đây là nguyên mẫu phục vụ học tập và nghiên cứu. Kết quả phụ thuộc vào dữ liệu đã nạp và cấu hình đang chạy; cần kiểm tra văn bản được dẫn trước khi áp dụng vào tình huống thực tế.

![Tổng quan hệ thống](image_of_project/fig-system-overview-v2.png)

## Mục lục

- [Tính năng](#tính-năng)
- [Kiến trúc và cách hoạt động](#kiến-trúc-và-cách-hoạt-động)
- [Cấu trúc repository](#cấu-trúc-repository)
- [Chạy thử](#chạy-thử)
- [Chuẩn bị dữ liệu](#chuẩn-bị-dữ-liệu)
- [Nghiên cứu và đánh giá](#nghiên-cứu-và-đánh-giá)
- [Video demo](#video-demo)

## Tính năng

| Khu vực                         | Chức năng chính                                                                                                                                                                             |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Hỏi đáp pháp luật** | Đặt câu hỏi, xem câu trả lời và trích dẫn, mở văn bản liên quan, lưu và tìm lại hội thoại. Giao diện cho phép chọn nguồn dữ liệu và một số cấu hình truy xuất. |
| **Văn bản pháp luật**  | Tìm kiếm và lọc văn bản, duyệt kho, đọc nội dung theo điều/khoản, xem thông tin hiệu lực, tải hoặc xuất tài liệu khi dữ liệu hỗ trợ.                                  |
| **Quản trị tài liệu**  | Xem trước file/metadata, tải tài liệu lên, theo dõi tác vụ, duyệt tài liệu chờ xuất bản và cập nhật trạng thái hiệu lực theo quyền truy cập.                           |
| **Benchmark artifact**     | Xem báo cáo thực nghiệm đã tạo và thử các phương án truy xuất trên artifact đã chuẩn bị.                                                                                    |

### Giao diện

| Hỏi đáp và căn cứ                                       | Tìm kiếm và đọc văn bản                                  |
| ------------------------------------------------------------- | --------------------------------------------------------------- |
| ![Giao diện hỏi đáp](image_of_project/fig-ui-chat1.1.png) | ![Giao diện xem văn bản](image_of_project/fig-ui-viewer.png) |

| Xem trước, nạp tài liệu                                      | Theo dõi tác vụ và tài liệu                                        |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------ |
| ![Giao diện nạp tài liệu](image_of_project/fig-ui-ingest.png) | ![Giao diện theo dõi tài liệu](image_of_project/fig-ui-task-doc.png) |

Các ảnh là màn hình minh họa được lưu trong repository; nội dung thực tế tùy dữ liệu và cấu hình đang chạy.

## Kiến trúc và cách hoạt động

![Kiến trúc ứng dụng](architecture/main_project_architecture.svg)

Giao diện `frontend_web` là ứng dụng HTML/CSS/JavaScript được Nginx phục vụ. Các yêu cầu `/api` đi đến `backend_api` (FastAPI), nơi điều phối tài khoản, hội thoại, tìm kiếm, hỏi đáp và quản trị tài liệu. `data_pipeline` xử lý tài liệu; `ai_rag_engine` cung cấp truy xuất và tổng hợp câu trả lời cho nhánh artifact.

| Thành phần             | Vai trò                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------- |
| **MongoDB**        | Nội dung/metadata tài liệu, trạng thái tác vụ, hội thoại, phiên đăng nhập. |
| **Neo4j**          | Cấu trúc và quan hệ giữa các thực thể pháp lý để mở rộng ngữ cảnh.      |
| **MinIO**          | File tài liệu gốc và đối tượng đã xuất bản.                                 |
| **Redis + Celery** | Hàng đợi và worker xử lý tài liệu ngoài luồng request.                        |
| **Qdrant**         | Kho vector tùy chọn cho đường truy xuất dùng embedding.                          |

### Luồng hỏi đáp

![Luồng hỏi đáp](image_of_project/fig-qa-pipeline-v2.png)

1. Giao diện gửi câu hỏi và nguồn dữ liệu đã chọn đến `POST /api/v1/rag/query`.
2. Backend tìm đoạn hoặc văn bản liên quan. Với kho đã nạp, hệ thống truy vấn dữ liệu sản phẩm và có thể mở rộng theo quan hệ Neo4j. Với chế độ artifact, engine hỗ trợ BM25, dense/hybrid, graph và rerank theo cấu hình.
3. Các căn cứ được xếp hạng và gắn thông tin nguồn. Nếu bật dịch vụ LLM, hệ thống tổng hợp câu trả lời từ ngữ cảnh này; khi không tổng hợp được, API vẫn có đường trả lời dựa trên căn cứ và thông báo trạng thái.
4. Giao diện hiển thị câu trả lời, trích dẫn và liên kết quay về văn bản khi có dữ liệu tương ứng.

**Kho ứng dụng** là dữ liệu đã import/ingest vào các dịch vụ lưu trữ. **Artifact benchmark** là các file chunks/nodes/edges và báo cáo được dựng cho thực nghiệm. Khởi động container không tự tạo các tập dữ liệu đó.

### Luồng nạp tài liệu

![Luồng nạp tài liệu](image_of_project/fig-ingest-flow-v2.png)

1. Người có quyền chọn file, chạy **preview** để đọc thử nội dung, metadata và cấu trúc điều/khoản; có thể chỉnh metadata.
2. Sau khi xác nhận upload, backend trả `task_id` và gửi công việc qua Redis cho Celery worker.
3. Worker xử lý file, lưu nội dung/metadata vào MongoDB, file vào MinIO và dữ liệu quan hệ vào Neo4j theo pipeline. Qdrant có thể tham gia nếu bật chỉ mục vector.
4. Tài liệu vào hàng chờ duyệt. Người có quyền xuất bản hoặc từ chối, rồi có thể cập nhật hiệu lực và quan hệ phiên bản.

## Cấu trúc repository

```text
Legal_system_QA/
├── frontend_web/       # Giao diện HTML đang dùng, Nginx và API proxy
├── backend_api/        # FastAPI: auth, chat, search/RAG, ingestion
├── data_pipeline/      # Đọc, chuẩn hóa, parse, lưu và đồng bộ graph; Celery worker
├── ai_rag_engine/       # Retrieval, graph expansion, rerank, answer synthesis
├── scripts/             # Dựng dữ liệu, import, chạy benchmark, đánh giá
├── configs/             # Cấu hình thí nghiệm
├── shared_config/       # Đọc cấu hình và secret dùng chung
├── architecture/        # Sơ đồ kiến trúc SVG
├── image_of_project/    # Ảnh minh họa và ảnh giao diện
├── infra/               # Dữ liệu runtime và cấu hình hạ tầng
├── docker-compose.yml   # Các dịch vụ chạy cục bộ
└── .env.keys.example    # Mẫu cấu hình key
```

Xem thêm [sơ đồ luồng truy vấn](architecture/query_rag_flow.svg) và [sơ đồ dữ liệu lưu trữ](architecture/storage_data_model.svg).

## Chạy thử

**Yêu cầu:** Docker và Docker Compose v2. Tính năng tổng hợp bằng LLM hoặc OCR qua dịch vụ ngoài cần key của nhà cung cấp tương ứng.

1. Tạo file cấu hình cục bộ và điền key cần dùng:

   ```bash
   cp .env.keys.example .env.keys
   ```

   Trên PowerShell dùng `Copy-Item .env.keys.example .env.keys`. File `.env.keys` được mount vào backend/worker và đã có trong `.gitignore`. Vẫn cần tạo file này để Compose mount dù chưa dùng dịch vụ ngoài.

2. Khởi động giao diện cùng các dịch vụ cốt lõi:

   ```bash
   docker compose --profile ui up -d --build
   ```

   Nếu dùng Qdrant, thêm `--profile vector` trước `up`.

3. Mở các địa chỉ:

   | Dịch vụ         | Địa chỉ                   |
   | ----------------- | ---------------------------- |
   | Giao diện        | http://localhost:8501        |
   | API và Swagger   | http://localhost:8000/docs   |
   | Kiểm tra backend | http://localhost:8000/health |
   | Neo4j Browser     | http://localhost:7474        |
   | MinIO Console     | http://localhost:9001        |

4. Dừng hệ thống:

   ```bash
   docker compose --profile ui --profile vector down
   ```

Dữ liệu runtime nằm trong `infra/data/` và không được commit. Một bản clone mới có thể mở được giao diện nhưng tìm kiếm/hỏi đáp cần dữ liệu ở bước tiếp theo.

## Chuẩn bị dữ liệu

Repository lưu source và script, không đóng gói toàn bộ corpus, artifact sinh ra hoặc database cục bộ. Trên máy mới, cần khôi phục dữ liệu runtime hoặc dựng/import lại dữ liệu phù hợp.

Ví dụ, **sau khi đã có** artifact TVPL tại `artifacts/benchmark_artifacts/`, import văn bản và graph vào hệ thống:

```bash
docker compose exec backend python -m data_pipeline.artifact_import --dataset greennode_tvpl_retrieval_vn
docker compose exec backend python -m data_pipeline.artifact_graph_import --dataset greennode_tvpl_retrieval_vn
```

Artifact lớn có thể cần import theo batch; xem tham số của `data_pipeline/artifact_graph_import.py`. Với tài liệu riêng, dùng trang **Quản trị tài liệu** theo trình tự preview → upload → theo dõi task → duyệt/xuất bản. Sau đó kiểm tra tìm kiếm và viewer trước khi thử hỏi đáp.

## Nghiên cứu và đánh giá

Các script trong `scripts/` và cấu hình trong `configs/` hỗ trợ so sánh cách truy xuất, chất lượng căn cứ và câu trả lời. Ví dụ cấu hình đánh giá ba nhánh TVPL: [`configs/experiments/tvpl_three_way_llm_judge.yaml`](configs/experiments/tvpl_three_way_llm_judge.yaml). Kết quả sinh dưới `artifacts/` là dữ liệu cục bộ, không có sẵn sau khi clone.

Ảnh và sơ đồ ở trên mô tả **luồng thiết kế và giao diện**, không đại diện cho số liệu đánh giá. Chỉ nên trích dẫn kết quả benchmark cùng đúng corpus, cấu hình và lần chạy.

## Video demo

Link YouTube: _Sẽ cập nhật sau khi video được đăng._
