FROM python:3.11.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile /app/
COPY src /app/src
COPY tests /app/tests

RUN pytest -q

CMD ["python", "-m", "yubi_valuation.cli", "run", "--seed", "42", "--n-bonds", "2500"]
