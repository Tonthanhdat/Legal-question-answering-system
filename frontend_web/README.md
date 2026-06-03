# Frontend Web

Frontend HTML/CSS/JS mới của dự án nằm ở thư mục này.

## Mục tiêu

- thay thế dần `frontend_ui/app.py` dùng Streamlit
- giữ nguyên backend API hiện tại
- bám đúng các use case product đã có:
  - hỏi đáp pháp luật
  - văn bản pháp luật
  - benchmark artifact
  - quản trị tài liệu

## Kiến trúc

- `index.html`: vỏ ứng dụng
- `styles.css`: giao diện
- `app.js`: SPA state + render + gọi API
- `nginx.conf`: reverse proxy `/api/*` và `/health` sang backend
- `Dockerfile`: image static frontend dùng `nginx:alpine`

## Ghi chú

- backend contract không đổi
- `frontend_ui/` vẫn được giữ lại như bản legacy/fallback
- nếu cần rollback, chỉ cần đổi `docker-compose.yml` quay về `./frontend_ui/Dockerfile`
