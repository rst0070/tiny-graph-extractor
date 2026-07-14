install:
	pip install -r requirements.txt

train-grpo:
	python -m src.train.grpo --config config/qwen3.5-0.8b-grpo.2.yaml

eval-0.8:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --content-as-list \
	  --prompt-variant minimal \
	  --batch-size 32 \
	  --predictions-out outputs/eval/qwen3.5-0.8b-pretrained-minimal-testset.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-pretrained-minimal-testset.jsonl \
	  --method pretrained:Qwen3.5-0.8B:minimal:testset \
	  --output outputs/eval/qwen3.5-0.8b-pretrained-minimal-testset.json

eval-0.8-schema-examples:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --content-as-list \
	  --prompt-variant schema_examples \
	  --batch-size 32 \
	  --predictions-out outputs/eval/qwen3.5-0.8b-pretrained-schema-examples-testset.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-pretrained-schema-examples-testset.jsonl \
	  --method pretrained:Qwen3.5-0.8B:schema_examples:testset \
	  --output outputs/eval/qwen3.5-0.8b-pretrained-schema-examples-testset.json

# Evaluate a GRPO checkpoint. Override ADAPTER to pick the checkpoint dir:
#   make eval-grpo ADAPTER=outputs/qwen3.5-0.8b-grpo/1/step_2000
ADAPTER ?= outputs/qwen3.5-0.8b-grpo/1/step_2000
eval-grpo:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path $(ADAPTER) \
	  --content-as-list \
	  --prompt-variant schema_examples \
	  --batch-size 32 \
	  --predictions-out outputs/eval/qwen3.5-0.8b-grpo-schema-examples-testset.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-grpo-schema-examples-testset.jsonl \
	  --method finetuned:grpo:schema_examples:testset \
	  --output outputs/eval/qwen3.5-0.8b-grpo-schema-examples-testset.json

eval-api:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode api \
	  --api-model gemini-2.5-flash-lite \
	  --prompt-variant schema_examples \
	  --predictions-out outputs/eval/api-gemini-2.5-flash-lite-schema-examples-testset.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/api-gemini-2.5-flash-lite-schema-examples-testset.jsonl \
	  --method api:gemini-2.5-flash-lite:schema_examples \
	  --output outputs/eval/api-gemini-2.5-flash-lite-schema-examples-testset.json

test:
	pytest tests/
