import os
os.environ["USE_TF"] = "0"  # Tell transformers to skip TensorFlow

from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch

# Sample dataset
data = {
    "text": [
        "open youtube", "launch camera", "start calculator", "open chrome",
        "open files", "shutdown", "turn off system", "browse videos",
        "check pictures", "calculate something", "view file manager", "power off"
    ],
    "label": [
        0, 1, 2, 3, 4, 5, 5, 0, 1, 2, 4, 5  # Labels aligned to your command set
    ]
}

# Label map
label2id = {
    "open_youtube": 0,
    "open_camera": 1,
    "open_calculator": 2,
    "open_chrome": 3,
    "open_files": 4,
    "shutdown": 5
}

dataset = Dataset.from_dict(data)

# Load tokenizer and model
model_checkpoint = "prajjwal1/bert-tiny"
tokenizer = BertTokenizer.from_pretrained(model_checkpoint)

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize, batched=True)

model = BertForSequenceClassification.from_pretrained(
    model_checkpoint, num_labels=len(label2id)
)

# Define training arguments
args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="no",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_steps=5,
    save_total_limit=1
)

# Train
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer
)

trainer.train()

# Save model and tokenizer
model.save_pretrained("./intent_model")
tokenizer.save_pretrained("./intent_model")
