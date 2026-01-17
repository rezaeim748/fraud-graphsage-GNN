FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gnn_fraud ./gnn_fraud
COPY tests ./tests
COPY pyproject.toml .
CMD ["python", "-m", "gnn_fraud.train_and_eval"]
