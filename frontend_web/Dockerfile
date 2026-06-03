FROM nginx:alpine

COPY ./frontend_web/nginx.conf /etc/nginx/conf.d/default.conf
COPY ./frontend_web/index.html /usr/share/nginx/html/index.html
COPY ./frontend_web/styles.css /usr/share/nginx/html/styles.css
COPY ./frontend_web/app.js /usr/share/nginx/html/app.js

EXPOSE 8501

CMD ["nginx", "-g", "daemon off;"]
