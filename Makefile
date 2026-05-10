install:
	pip install -r requirements.txt

train-sft:
	python -m src.train.sft --config config/qwen2.5-0.5b-sft.yaml

test:
	pytest tests/