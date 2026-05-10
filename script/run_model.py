from unsloth import FastLanguageModel
import time
import torch
from typing import Literal

sys_prompt = """System: Extract entities and relations from the given text.
Respond with JSON only. Format:
{"entities":["entity1","entity2"],"relations":[{"head":"entity","relation":"relation_type","tail":"entity"}]}
Relations must use the entity names exactly as they appear in the entities list."""


def get_model(model_name: Literal["Qwen2.5-0.5B", "Qwen3.5-0.8B"]) -> tuple[str, bool]:
    match model_name:
        case "Qwen2.5-0.5B":
            return "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit", False
        case "Qwen3.5-0.8B":
            return "unsloth/Qwen3.5-0.8B", True
        case _:
            raise ValueError(f"Invalid model name: {model_name}")


def create_chat_message(
    role: str,
    text: str,
    is_multimodal: bool = False,
) -> dict:
    if is_multimodal:
        return {"role": role, "content": [{"type": "text", "text": text}]}
    else:
        return {"role": role, "content": text}


def main():
    model_name, is_multimodal = get_model("Qwen2.5-0.5B")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=1024,
        load_in_4bit=True,
    )
    print(type(model))
    print(type(tokenizer))

    messages = [
        create_chat_message(
            role="system",
            text=sys_prompt,
            is_multimodal=is_multimodal,
        ),
        create_chat_message(
            role="user",
            text="Oxygen was discovered by Carl Wilhelm Scheele in 1772, though it was also independently discovered by Joseph Priestley in 1774. Antoine Lavoisier named the element and recognized its role in combustion.",
            is_multimodal=is_multimodal,
        ),
    ]

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )

    if isinstance(inputs, torch.Tensor):
        input_ids = inputs.to(model.device)
    else:
        input_ids = inputs["input_ids"].to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            use_cache=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - start  # seconds

    prompt_len = input_ids.shape[1]
    raw = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

    print(raw)
    print(latency)


if __name__ == "__main__":
    main()
