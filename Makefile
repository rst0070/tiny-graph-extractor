install:
	pip install -r requirements.txt

train-sft:
	python -m src.train.sft --config config/qwen2.5-0.5b-sft.yaml

train-sft-0.8:
	python -m src.train.sft --config config/qwen3.5-0.8b-sft.yaml

eval-0.5:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit \
	  --no-content-as-list \
	  --prompt-variant minimal \
	  --output outputs/eval/qwen2.5-0.5b-pretrained-minimal.json

eval-0.8:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --content-as-list \
	  --prompt-variant minimal \
	  --output outputs/eval/qwen3.5-0.8b-pretrained-minimal.json

eval-0.8-schema-examples:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --content-as-list \
	  --prompt-variant schema_examples \
	  --output outputs/eval/qwen3.5-0.8b-pretrained-schema-examples.json

eval-0.8-finetuned-step20000:
	python \
	  -m script.run_evaluation \
	  --test-file data/evaluation_set.json \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path outputs/qwen3.5-0.8b-sft/step_20000 \
	  --content-as-list \
	  --prompt-variant minimal \
	  --output outputs/eval/qwen3.5-0.8b-sft-step20000-minimal.json

eval-0.8-finetuned-step20000-validation:
	python \
	  -m script.run_evaluation \
	  --source rebel-validation \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path outputs/qwen3.5-0.8b-sft/step_20000 \
	  --content-as-list \
	  --prompt-variant minimal \
	  --output outputs/eval/qwen3.5-0.8b-sft-step20000-minimal-validation.json

test:
	pytest tests/