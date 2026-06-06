FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml .
RUN pip install -e ".[web]" --quiet

COPY . .
EXPOSE 8501

CMD ["papyr-web", "--server.address", "0.0.0.0"]
