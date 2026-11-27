
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id="unsloth/gemma-3-4b-it-bnb-4bit",
    local_dir="/root/llmExp/models/gemma-3-4b-it-4bit",
    max_workers=4,
)
print("DOWNLOADED", path, flush=True)
