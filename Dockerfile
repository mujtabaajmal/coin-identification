# ===============================
# Dockerfile for World Coin Recognition API
# ===============================

# 1️⃣ Use lightweight Python image
FROM python:3.10-slim

# 2️⃣ Set working directory inside container
WORKDIR /app

# 3️⃣ Copy everything from production folder into the image
COPY . /app

# 4️⃣ Install system dependencies for OpenCV and EasyOCR
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# 5️⃣ Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 6️⃣ Expose port 7860 for FastAPI
EXPOSE 7860

# 7️⃣ Run the API
CMD ["python", "api.py"]
