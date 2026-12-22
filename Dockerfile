FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY jobfit ./jobfit
COPY data ./data
RUN pip install --no-cache-dir ".[llm]"
EXPOSE 8000
CMD ["uvicorn", "jobfit.api:app", "--host", "0.0.0.0", "--port", "8000"]
