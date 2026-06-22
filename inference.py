import os
from dotenv import load_dotenv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "./model")
BASE_MODEL  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

SYSTEM_PROMPT = (
    "You are a knowledgeable and compassionate medical assistant. "
    "Provide clear, accurate, and concise answers to patient questions. "
    "Always remind patients to consult a qualified doctor for diagnosis and treatment."
)

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, MODEL_PATH)
    model.eval()
    return tokenizer, model

def chat(tokenizer, model, question: str) -> str:
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
        f"<|user|>\n{question.strip()}</s>\n"
        f"<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("<|assistant|>")[-1].strip()

if __name__ == "__main__":
    print("Loading model...")
    tokenizer, model = load_model()
    print("MediChat ready! Type 'quit' to exit.\n")
    while True:
        q = input("You: ").strip()
        if q.lower() == "quit":
            break
        print(f"MediChat: {chat(tokenizer, model, q)}\n")
