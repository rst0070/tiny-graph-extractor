"""Upload a LoRA adapter checkpoint to the Hugging Face Hub.

Usage (run as a module from the project root):
    python -m script.upload_model_lora --checkpoint outputs/qwen3.5-0.8b-grpo/1/step_2000
"""

import argparse

from huggingface_hub import HfApi

REPO_ID = "rst0070/tiny-graph-extractor-qwen3.5-0.8b-lora"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the LoRA adapter checkpoint dir to upload",
    )
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=args.checkpoint, repo_id=REPO_ID, repo_type="model")


if __name__ == "__main__":
    main()
