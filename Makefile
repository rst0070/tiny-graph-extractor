install:
	pip install -r requirements.txt

train:
	python -m src.train --config config/qwen2.5-0.5b.yaml
