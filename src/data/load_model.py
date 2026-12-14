import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-0.6B-Base"
model_path = "P:/yaPT/models"
device = "cuda" if torch.cuda.is_available() else "cpu"



# Loads the tokenizer from the local folder:
# - vocab
# - tokenization rules
# - special tokens
# - tokenizer config
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Loads the model from the same local folder:
# - reads config.json to build the architecture
# - finds the .safetensors weight file
# - creates the model and fills it with the pretrained weights
# - moves the finished model to the GPU (or keeps it on the CPU)
model = AutoModelForCausalLM.from_pretrained(model_path).to(device)

print(f"Loaded {model_id} successfully!")
print(f"Device: {device}")
print(f"Model type: {model.config.model_type}")
print(f"Parameters: {model.num_parameters():,}")
