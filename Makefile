install:
	pip install -r requirements.txt

train-sft:
	python -m src.train.sft --config config/qwen2.5-0.5b-sft.yaml

train-sft-0.8:
	python -m src.train.sft --config config/qwen3.5-0.8b-sft.yaml

train-grpo:
	python -m src.train.grpo --config config/qwen3.5-0.8b-grpo.1.yaml

eval-0.5:
	python \
	  -m script.run_inference \
	  --test-file data/evaluation_set.json \
	  --mode pretrained \
	  --model-name unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit \
	  --no-content-as-list \
	  --prompt-variant minimal \
	  --predictions-out outputs/eval/qwen2.5-0.5b-pretrained-minimal.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen2.5-0.5b-pretrained-minimal.jsonl \
	  --method pretrained:Qwen2.5-0.5B:minimal \
	  --output outputs/eval/qwen2.5-0.5b-pretrained-minimal.json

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

eval-0.8-finetuned-step20000:
	python \
	  -m script.run_inference \
	  --test-file data/evaluation_set.json \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path outputs/qwen3.5-0.8b-sft/step_20000 \
	  --content-as-list \
	  --prompt-variant minimal \
	  --predictions-out outputs/eval/qwen3.5-0.8b-sft-step20000-minimal.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-sft-step20000-minimal.jsonl \
	  --method finetuned:step_20000:minimal \
	  --output outputs/eval/qwen3.5-0.8b-sft-step20000-minimal.json

eval-0.8-finetuned-step20000-validation:
	python \
	  -m script.run_inference \
	  --source rebel-validation \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path outputs/qwen3.5-0.8b-sft/step_20000 \
	  --content-as-list \
	  --prompt-variant minimal \
	  --predictions-out outputs/eval/qwen3.5-0.8b-sft-step20000-minimal-validation.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-sft-step20000-minimal-validation.jsonl \
	  --method finetuned:step_20000:minimal:validation \
	  --output outputs/eval/qwen3.5-0.8b-sft-step20000-minimal-validation.json

eval-api:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode api \
	  --api-model gemini-2.5-flash-lite \
	  --prompt-variant schema_examples \
	  --predictions-out outputs/eval/api-gemini-2.5-flash-lite-schema-examples.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/api-gemini-2.5-flash-lite-schema-examples-testset.jsonl \
	  --method api:gemini-2.5-flash-lite:schema_examples \
	  --output outputs/eval/api-gemini-2.5-flash-lite-schema-examples-testset.json

test:
	pytest tests/