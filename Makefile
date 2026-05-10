install:
	pip install -r requirements.txt

train-sft:
	python -m src.train.sft --config config/qwen2.5-0.5b-sft.yaml

eval-0.5:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit \
	  --no-content-as-list \
	  --output outputs/eval/qwen2.5-0.5b-pretrained.json

eval-0.8:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --content-as-list \
	  --output outputs/eval/qwen3.5-0.8b-pretrained.json

test:
	pytest tests/