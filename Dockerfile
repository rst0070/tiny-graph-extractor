FROM nvcr.io/nvidia/pytorch:26.03-py3

RUN apt-get update
WORKDIR /app
COPY ./pyproject.toml /app/pyproject.toml
RUN pip install ".[train]"

COPY ./ /app/