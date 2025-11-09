# --- Base Image ---
# Start with an official, lightweight Python 3.11 image.
FROM python:3.11-slim-bookworm

# --- Metadata ---
LABEL author="Your Name"
LABEL project="LDR to HDR Converter"

# --- System Setup ---
# Set the working directory inside the container.
WORKDIR /app

# Install system-level dependencies required by OpenCV and Pillow.
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# --- Python Environment Setup ---
# Copy ONLY the requirements file first. This optimizes Docker's caching.
COPY requirements.txt .

# Install the general Python packages from your requirements file.
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# IMPORTANT: Now, install the correct CPU-only version of PyTorch separately.
# This avoids all version conflicts from your original requirements file.
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# --- Application Code ---
# Copy all of your project files (the entire current directory)
# into the /app directory inside the container.
COPY . .

# --- Networking ---
# Expose the port that Gradio runs on.
EXPOSE 7860

# --- Run Command ---
# The command that will be executed when a container is started from this image.
# It will launch your Gradio application.
CMD ["python", "app.py"]