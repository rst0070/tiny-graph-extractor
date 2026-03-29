from unsloth import FastLanguageModel
import time
import argparse
import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.modeling_utils import PreTrainedModel

sys_prompt = """System: Extract entities and relations from the given text.
Respond with JSON only. Format:
{"entities":["entity1","entity2"],"relations":[{"head":"entity","relation":"relation_type","tail":"entity"}]}
Relations must use the entity names exactly as they appear in the entities list."""


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
        max_seq_length=1024,
        load_in_4bit=True,
    )
    print(type(model))
    print(type(tokenizer))
    # print(assert isinstance(model, FastLanguageModel))
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    assert isinstance(model, PreTrainedModel)
    return
    # FastLanguageModel.for_inference(model)

    text = "The New York Times reported that New York City will host the 2028 Olympic qualifying events."

    messages = [
        {
            "role": "system",
            "content": sys_prompt,
        },
        {"role": "user", "content": f"Extract entities and relations from the following text:\n\n{text}"},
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
    latency = (time.perf_counter() - start)  # seconds

    prompt_len = input_ids.shape[1]
    raw = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

    print(raw)
    print(latency)

if __name__ == "__main__":
    main()