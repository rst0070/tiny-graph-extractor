# from unsloth import FastLanguageModel

# model, tokenizer = FastLanguageModel.from_pretrained(
#     model_name="unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
#     max_seq_length=1024,
#     load_in_4bit=True,
#     dtype=None,
# )

# model = FastLanguageModel.get_peft_model(
#     model,
#     r=16,
#     lora_alpha=16,
#     lora_dropout=0,
#     target_modules=[
#         "q_proj", "k_proj", "v_proj", "o_proj",
#         "gate_proj", "up_proj", "down_proj",
#     ],
#     bias="none",
#     use_gradient_checkpointing="unsloth",
#     random_state=42,
#     max_seq_length=1024,
# )

# print(type(model))


from datasets import load_dataset as hf_load_dataset

raw_dataset = hf_load_dataset(
    "Babelscape/rebel-dataset", split="train", trust_remote_code=True
)

print(type(raw_dataset))
