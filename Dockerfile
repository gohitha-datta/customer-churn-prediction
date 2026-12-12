# 1. Use Python 3.14 as our base environment
FROM python:3.14-slim

# 2. Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# 3. Set the working directory inside the container
WORKDIR /app

# 4. Install the XGBoost runtime dependency
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 5. Copy requirements.txt into the container
COPY requirements.txt .

# 6. Install Python dependencies
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

# 7. Copy the complete project into the container
COPY . .

# 8. Expose Streamlit's default port
EXPOSE 8501

# 9. Start the Streamlit application
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]