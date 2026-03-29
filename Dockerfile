FROM nvcr.io/nvidia/pytorch:26.03-py3

RUN apt-get update
COPY ./requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY ./ /app/
WORKDIR /app
CMD ["make", "train"]