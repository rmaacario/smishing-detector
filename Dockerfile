FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt requirements-service.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt

COPY smishing smishing
COPY service service
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
