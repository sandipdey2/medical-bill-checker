# Optional local image for docker-compose.monitoring.yml. Not used by Streamlit Community Cloud.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY billcheck ./billcheck
COPY data/samples ./data/samples
COPY data/processed ./data/processed
COPY models ./models
COPY params.yaml app.py ./
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "billcheck.api:app", "--host", "0.0.0.0", "--port", "8000"]
