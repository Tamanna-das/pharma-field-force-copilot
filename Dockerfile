# One image, two services (api + ui) chosen by the command in docker-compose.yml
FROM python:3.12-slim
WORKDIR /app
# copy requirements first -> Docker caches the pip layer; code edits don't reinstall packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# build DB + index at image build time so the container starts ready
RUN python -m data.seed_hcp && python -m ingest.build_index
EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
