import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

# -----------------------------
# 1. Load Dataset
# -----------------------------
with open("travel_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []

for item in data:
    prompt = f"""
### Instruction:
{item['instruction']}

### Response:
{item['response']}
"""
    texts.append(prompt)

dataset = Dataset.from_dict({"text": texts})

# -----------------------------
# 2. Load Base Model
# -----------------------------
model_name = "microsoft/phi-3-mini-4k-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu"
)

# -----------------------------
# 3. Tokenization
# -----------------------------
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )

tokenized_dataset = dataset.map(tokenize, batched=True)

# -----------------------------
# 4. LoRA Configuration
# -----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# -----------------------------
# 5. Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./lora-output",
    per_device_train_batch_size=1,
    num_train_epochs=3,
    logging_steps=1,
    save_steps=10,
    learning_rate=2e-4,
    fp16=False
)

# -----------------------------
# 6. Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
)

# -----------------------------
# 7. Train
# -----------------------------
trainer.train()

# -----------------------------
# 8. Save LoRA Adapter
# -----------------------------
model.save_pretrained("./lora-adapter")
tokenizer.save_pretrained("./lora-adapter")

print("✅ Fine-tuning complete. Adapter saved.")
