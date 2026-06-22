# MediChat — Medical Q&A Chatbot (Fine-tuned TinyLlama)

Fine-tuned **TinyLlama-1.1B** on 50k medical Q&A records using LoRA (PEFT).  
Trained on Kaggle (2× T4 GPUs), 4 epochs, effective batch size 32.

## Model
- Base: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Dataset: `lavita/ChatDoctor-HealthCareMagic-100k` (filtered to 50k)
- Fine-tuning: LoRA (r=16, alpha=32) on `q_proj` + `v_proj`
- Weights: included in `model/` folder (LoRA adapter, ~9MB)

## Setup

```bash
pip install -r requirements.txt
```

## Inference

```bash
# Unzip model weights first
unzip medical-chatbot-model.zip -d model/

python inference.py
```

## Training
See `notebook.ipynb` for full training pipeline.

> ⚠️ This is a demo project. Always consult a qualified doctor for medical advice.
