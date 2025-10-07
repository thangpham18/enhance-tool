# Dùng Python 3.10 nhẹ và ổn định
FROM python:3.10-slim

# Tạo thư mục làm việc trong container
WORKDIR /app

# Copy toàn bộ file trong project vào thư mục /app
COPY . .

# Cài đặt các thư viện cần thiết
RUN pip install --no-cache-dir -r requirements.txt

# Mở cổng cho Cloud Run (luôn dùng 8080)
EXPOSE 8080

# Lệnh khởi động FastAPI bằng uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
