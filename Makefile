install:
	pip install ".[train]"

install-test:
	pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[test]"

install-experiment:
	pip install ".[experiment]"

train-grpo:
	python -m src.train.grpo --config config/qwen3.5-0.8b-grpo.3.yaml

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
	  --gold-file data/testset.json \
	  --output data/result/schema_examples_qwen3.5-0.8b-pretrained.json

ADAPTER_ROOT ?= outputs/qwen3.5-0.8b-grpo
CONFIG_VERSION ?= 1
ADAPTER_STEP ?= step_2000
PROMPT_VARIANT ?= schema_examples
eval-grpo:
	python \
	  -m script.run_inference \
	  --test-file data/testset.json \
	  --mode finetuned \
	  --model-name unsloth/Qwen3.5-0.8B \
	  --adapter-path $(ADAPTER_ROOT)/$(CONFIG_VERSION)/$(ADAPTER_STEP) \
	  --content-as-list \
	  --prompt-variant $(PROMPT_VARIANT) \
	  --batch-size 32 \
	  --predictions-out outputs/eval/qwen3.5-0.8b-grpo-$(CONFIG_VERSION)-$(ADAPTER_STEP)-$(PROMPT_VARIANT)-testset.jsonl
	python \
	  -m script.run_evaluation \
	  --predictions outputs/eval/qwen3.5-0.8b-grpo-$(CONFIG_VERSION)-$(ADAPTER_STEP)-$(PROMPT_VARIANT)-testset.jsonl \
	  --method finetuned:grpo:$(PROMPT_VARIANT):testset \
	  --gold-file data/testset.json \
	  --output data/result/$(PROMPT_VARIANT)_qwen3.5-0.8b-grpo-$(CONFIG_VERSION)-$(ADAPTER_STEP).json
	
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
	  --predictions outputs/eval/api-gemini-2.5-flash-lite-schema-examples.jsonl \
	  --method api:gemini-2.5-flash-lite:schema_examples \
	  --gold-file data/testset.json \
	  --output data/result/schema-examples_gemini2.5-flash-lite.json

test:
	pytest tests/
