
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

model_path = "P:/yaPT/models"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nLoading Qwen3-0.6B-Base...")
print("Device:", device)


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)


# ==========================================
# 3. LOAD MODEL
# ==========================================

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True
).to(device)

model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. STREAMING INFERENCE FUNCTION
# ==========================================

def ask_stream_model(question):

    # Tokenization
    inputs = tokenizer(
        question,
        return_tensors="pt"
    ).to(device)

    # Streamer
    streamer = TextStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    print("\nQwen: ", end="", flush=True)

    start_time = time.time()

    # Generate response
    with torch.no_grad():

        model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            streamer=streamer
        )

    end_time = time.time()

    print("\n\nGeneration time:", round(end_time - start_time, 2), "seconds")


# ==========================================
# 5. INTERACTIVE CHAT LOOP
# ==========================================

print("\n" + "=" * 45)
print("       QWEN3-0.6B-BASE CHAT")
print("=" * 45)

print("\nType 'exit' or 'quit' to stop.")

while True:

    question = input("\nYou: ").strip()

    if not question:
        continue

    if question.lower() in ["exit", "quit"]:
        print("\nChat ended. Goodbye!")
        break

    ask_stream_model(question)
