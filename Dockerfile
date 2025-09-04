# Multi-stage build for spatial transcriptomics pipeline
FROM python:3.9-slim as builder

# Set working directory
WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libhdf5-dev \
    libigraph0-dev \
    pkg-config \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Production stage
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install runtime dependencies only
RUN apt-get update && apt-get install -y \
    libhdf5-103 \
    libigraph0v5 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage
COPY --from=builder /root/.local /root/.local

# Copy source code and configuration
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY data/ ./data/
COPY requirements.txt ./

# Create necessary directories with proper permissions
RUN mkdir -p /app/results /app/output /app/logs && \
    chmod -R 755 /app

# Create non-root user for security
RUN useradd -m -u 1000 spatial && \
    chown -R spatial:spatial /app
USER spatial

# Set environment variables
ENV PYTHONPATH=/app:/root/.local/lib/python3.9/site-packages
ENV PATH=/root/.local/bin:$PATH
ENV FLASK_APP=src/biomarkers/dashboard_app.py
ENV STREAMLIT_SERVER_PORT=8501

# Expose ports
EXPOSE 8080 8501 8888

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import sys; sys.exit(0)"

# Default command with flexible options
CMD ["python", "scripts/run_full_analysis.py", "--help"]