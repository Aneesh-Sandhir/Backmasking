FROM python:3.10-slim

WORKDIR /app

# Install system dependencies, including FFmpeg and audio libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the app code
COPY main.py .
COPY inputs/ inputs/
COPY transcriptions/ transcriptions/
COPY models/ models/

ENTRYPOINT ["python", "main.py"]