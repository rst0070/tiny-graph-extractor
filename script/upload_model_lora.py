"""Upload the LoRA adapter checkpoint to the Hugging Face Hub."""

from huggingface_hub import HfApi

CHECKPOINT = "outputs/qwen3.5-0.8b-sft/step_20000"
REPO_ID = "rst0070/tiny-graph-extractor-qwen3.5-0.8b-lora"


def main() -> None:
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=CHECKPOINT, repo_id=REPO_ID, repo_type="model")


if __name__ == "__main__":
    main()
