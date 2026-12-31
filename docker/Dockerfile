# Image de l'API. A construire depuis la RACINE du depot, apres l'entrainement :
#   docker build -f docker/Dockerfile -t faillite-api .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Les dependances d'abord : cette couche reste en cache si seul le code change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/

# L'API ne tourne pas en root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
