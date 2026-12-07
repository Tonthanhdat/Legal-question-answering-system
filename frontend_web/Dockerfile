# FILE MAP — frontend_web/Dockerfile
#
# Image runtime frontend: copy nginx config, index.html, styles.css và app.js vào
# nginx document root, expose 8501 và chạy nginx foreground. Không build bundle;
# JavaScript source được serve trực tiếp.

FROM nginx:alpine

COPY ./frontend_web/nginx.conf /etc/nginx/conf.d/default.conf
COPY ./frontend_web/index.html /usr/share/nginx/html/index.html
COPY ./frontend_web/styles.css /usr/share/nginx/html/styles.css
COPY ./frontend_web/app.js /usr/share/nginx/html/app.js

EXPOSE 8501

CMD ["nginx", "-g", "daemon off;"]
