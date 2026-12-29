# 1. Install Libraries
!pip -q install -U transformers datasets accelerate

# 2. Import libraries
import torch
import transformers

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)

print("Transformers version:", transformers.__version__)

# 3. Select device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

if device == "cpu":
    print("WARNING: GPU is recommended for faster training.")

# 4. Model and dataset names
MODEL_NAME = "distilgpt2"
DATASET_NAME = "vikp/textbook_quality_programming"

# 5. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Add separate padding token
tokenizer.add_special_tokens({"pad_token": "[PAD]"})

# 6. Load pretrained model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Resize embeddings because we added a new token
model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id

# 7. Load programming dataset
print("\nLoading programming dataset...")

dataset = load_dataset(
    DATASET_NAME,
    split="train"
)

dataset = dataset.shuffle(seed=42).select(
    range(min(3000, len(dataset)))
)

print("Books loaded:", len(dataset))

# 8. Tokenize dataset
def tokenize_function(examples):

    texts = [
        text if text else ""
        for text in examples["markdown"]
    ]

    return tokenizer(
        texts,
        truncation=False,
        add_special_tokens=False
    )

tokenized = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names
)

# 9. Divide text into chunks
BLOCK_SIZE = 256

def group_texts(examples):

    concatenated = {
        key: sum(examples[key], [])
        for key in examples.keys()
    }

    total_length = len(concatenated["input_ids"])

    total_length = (
        total_length // BLOCK_SIZE
    ) * BLOCK_SIZE

    result = {
        key: [
            values[i:i + BLOCK_SIZE]
            for i in range(0, total_length, BLOCK_SIZE)
        ]
        for key, values in concatenated.items()
    }

    return result

chunks = tokenized.map(
    group_texts,
    batched=True
)

# 10. Keep complete chunks
chunks = chunks.filter(
    lambda x: len(x["input_ids"]) == BLOCK_SIZE
)

chunks = chunks.shuffle(seed=42)

# Limit dataset size for Colab
chunks = chunks.select(
    range(min(12000, len(chunks)))
)

# 11. Split training and validation data
split = chunks.train_test_split(
    test_size=0.05,
    seed=42
)

train_data = split["train"]
eval_data = split["test"]

print("\nTraining chunks:", len(train_data))
print("Validation chunks:", len(eval_data))

# 12. Prepare training batches
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# 13. Training settings
training_args = TrainingArguments(
    output_dir="./tiny_gpt_v3",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=250,
    save_steps=250,
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    report_to="none"
)

# 14. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=data_collator
)

# 15. Start fine-tuning
print("\nStarting training...\n")

trainer.train()

# 16. Evaluate model
print("\nEvaluating model...")

evaluation = trainer.evaluate()

print("Evaluation results:", evaluation)

# 17. Save model and tokenizer
SAVE_PATH = "./tiny_gpt_v3"

trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("\nModel saved successfully!")

# 18. Text generation function
def generate(prompt):

    model.eval()

    model.to(device)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id
        )

    generated_text = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print("\nGPT OUTPUT:\n")
    print(generated_text)


# 19. Test prompts
print("\nTesting programming model...")

generate("Python is a programming language used for")

generate("A neural network learns by")

generate("In machine learning, backpropagation means")

generate("A Transformer model uses self attention to")

# ============================================================
# END OF TINY GPT V3
# ============================================================
