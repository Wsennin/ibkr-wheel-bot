FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for ib_insync (no X dependencies needed for headless)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Run the bot
CMD ["python", "-u", "main.py"]
