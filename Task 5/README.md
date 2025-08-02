
---

## ✅ Task 5: Mental Health Support Chatbot (Fine-Tuned)

**File:** `README_Task5_MentalHealth_FineTuned.md`

```markdown
# Task 5: Mental Health Support Chatbot (Fine-Tuned)

## Objective
Fine-tune a small LLM to respond empathetically to stress, anxiety, and wellness-related queries.

---

## 🔧 Model & Dataset
- Base Model: TinyLlama-1.1B-Chat-v1.0
- Dataset: EmpatheticDialogues (via Hugging Face)

---

## 🛠️ Steps

### Step 1: Install Dependencies
```python
!pip install -q -U bitsandbytes accelerate peft transformers datasets




Step 2: Load Model & Tokenizer (with LoRA)
python
Copy
Edit
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

bnb_config = BitsAndBytesConfig(load_in_8bit=True, bnb_8bit_use_double_quant=True, bnb_8bit_quant_type="nf4", bnb_8bit_compute_dtype="float16")

model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", quantization_config=bnb_config, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

model = prepare_model_for_kbit_training(model)


Step 3: Load Dataset
from datasets import load_dataset
dataset = load_dataset("Estwld/empathetic_dialogues_llm")



Step 4: Format Prompts
def format_prompt(example):
    messages = []
    for turn in example["conversations"]:
        role = "user" if turn.get("from") == "human" else "assistant"
        messages.append(f"<|{role}|>: {turn['value']}")
    return {"text": "\n".join(messages)}

formatted_dataset = dataset.map(format_prompt, remove_columns=dataset["train"].column_names)


Step 5: Tokenize
def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=512)

tokenized_dataset = formatted_dataset.map(tokenize, batched=True, remove_columns=["text"])


Step 6: Configure Training
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./tinyllama-empathetic-finetuned",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    logging_steps=20,
    save_steps=100,
    save_total_limit=2,
    learning_rate=2e-4,
    fp16=True,
    remove_unused_columns=False,
    report_to="none",
)



Step 7: Train the Model
from transformers import Trainer, DataCollatorForLanguageModeling

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    tokenizer=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

trainer.train()





✅ Skills Used
Hugging Face Transformers

PEFT with LoRA

Dataset formatting & tokenization

Safe, supportive language modeling

