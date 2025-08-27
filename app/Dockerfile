# syntax=docker/dockerfile:1
FROM python:3.11-slim

# --- System deps (audio tools used by mitdeeplearning.lab1) ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    abcmidi timidity \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Python deps (pin for reproducibility)
# Use CPU TensorFlow to keep image smaller; change to tensorflow==2.15.* if you prefer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code
COPY . .

# Where outputs (ABC + WAV) will be written
VOLUME ["/outputs"]

# Default command: run training (few epochs for demo) & sample a song
CMD ["python", "run_musicgen.py"]
