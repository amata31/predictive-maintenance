FROM python:3.12-slim

WORKDIR /app

# Install project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and trained model
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# Expose API port
EXPOSE 8000

# Start the API server
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
