import os
import gc
import random
import warnings
import numpy as np
import pandas as pd
import torch

from datasets import Dataset, DatasetDict

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
)

from peft import (
    PeftModel,
)

from rdkit.Chem import (
    MolFromSmiles,
    MolToSmiles,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

CONFIG = {

    "base_model":
    "google/flan-t5-base",

    "adapter_path":
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/uspto50k_adapter",

    "dataset_path":
    "/Data1/cm_22112025/drug_discovery_v2/datasets/raw/uspto_llm_clean.csv",

    "output_dir":
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/uspto_llm_adapter",

    "checkpoint_dir":
    "/Data1/cm_22112025/drug_discovery_v2/checkpoints/uspto_llm",

    "max_input_length": 256,
    "max_target_length": 128,

    "batch_size": 16,

    "gradient_accumulation_steps": 2,

    "learning_rate": 5e-5,

    "num_epochs": 5,

    "warmup_steps": 200,

    "seed": 42,
}

# ============================================================
# SYSTEM
# ============================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_seed(CONFIG["seed"])

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("USPTO-LLM CONTINUED TRAINING")
print("=" * 60)

# ============================================================
# RDKit
# ============================================================

def canonicalize_smiles(smiles):

    try:

        mol = MolFromSmiles(smiles)

        if mol is None:
            return None

        return MolToSmiles(
            mol,
            canonical=True,
        )

    except:
        return None


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

df = pd.read_csv(
    CONFIG["dataset_path"]
)

print(f"Dataset size: {len(df)}")

# ============================================================
# CLEANING
# ============================================================

df = df.dropna()

df["reactants"] = (
    df["reactants"]
    .astype(str)
)

df["products"] = (
    df["products"]
    .astype(str)
)

df["conditions_raw"] = (
    df["conditions_raw"]
    .astype(str)
)

df["reactants"] = (
    df["reactants"]
    .apply(canonicalize_smiles)
)

df["products"] = (
    df["products"]
    .apply(canonicalize_smiles)
)

df = df.dropna()

df = df.drop_duplicates(
    subset=[
        "reactants",
        "products",
    ]
)

print(f"Cleaned dataset: {len(df)}")

# ============================================================
# BUILD EXAMPLES
# ============================================================

examples = []

for _, row in df.iterrows():

    conditions = (
        row["conditions_raw"]
        .replace(".", " ")
        .strip()
    )

    input_text = (
        f"reaction: "
        f"{row['reactants']} | "
        f"{conditions}"
    )

    target_text = row["products"]

    examples.append({

        "input_text":
        input_text,

        "target_text":
        target_text,
    })

print(f"Examples: {len(examples)}")

# ============================================================
# SPLITS
# ============================================================

indices = np.random.permutation(
    len(examples)
)

train_end = int(
    0.85 * len(indices)
)

val_end = int(
    0.925 * len(indices)
)

train_idx = indices[:train_end]

val_idx = indices[
    train_end:val_end
]

test_idx = indices[val_end:]

def make_dataset(idxs):

    return Dataset.from_dict({

        "input_text":
        [examples[i]["input_text"] for i in idxs],

        "target_text":
        [examples[i]["target_text"] for i in idxs],
    })

dataset = DatasetDict({

    "train":
    make_dataset(train_idx),

    "validation":
    make_dataset(val_idx),

    "test":
    make_dataset(test_idx),
})

# ============================================================
# TOKENIZER
# ============================================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    CONFIG["base_model"]
)

def tokenize(example):

    model_inputs = tokenizer(

        example["input_text"],

        truncation=True,

        max_length=
        CONFIG["max_input_length"],
    )

    labels = tokenizer(

        text_target=
        example["target_text"],

        truncation=True,

        max_length=
        CONFIG["max_target_length"],
    )

    model_inputs["labels"] = (
        labels["input_ids"]
    )

    return model_inputs

tokenized = dataset.map(

    tokenize,

    remove_columns=[
        "input_text",
        "target_text",
    ],
)

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

base_model = (
    AutoModelForSeq2SeqLM
    .from_pretrained(
        CONFIG["base_model"],
        torch_dtype=torch.bfloat16,
    )
)

model = PeftModel.from_pretrained(
    base_model,
    CONFIG["adapter_path"],
    is_trainable=True,
)

model = model.to(DEVICE)

print("USPTO50K adapter loaded")

# ============================================================
# COLLATOR
# ============================================================

data_collator = (
    DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
    )
)

# ============================================================
# TRAINING ARGS
# ============================================================

training_args = (
    Seq2SeqTrainingArguments(

        output_dir=
        CONFIG["checkpoint_dir"],

        num_train_epochs=
        CONFIG["num_epochs"],

        per_device_train_batch_size=
        CONFIG["batch_size"],

        per_device_eval_batch_size=
        CONFIG["batch_size"],

        gradient_accumulation_steps=
        CONFIG[
            "gradient_accumulation_steps"
        ],

        learning_rate=
        CONFIG["learning_rate"],

        warmup_steps=
        CONFIG["warmup_steps"],

        bf16=True,

        logging_steps=25,

        eval_strategy="steps",

        eval_steps=250,

        save_steps=250,

        save_total_limit=2,

        predict_with_generate=True,

        generation_max_length=128,

        generation_num_beams=5,

        lr_scheduler_type="cosine",

        report_to="none",

        remove_unused_columns=True,
    )
)

# ============================================================
# TRAINER
# ============================================================

trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=
    tokenized["train"],

    eval_dataset=
    tokenized["validation"],

    tokenizer=tokenizer,

    data_collator=data_collator,
)

# ============================================================
# TRAINING
# ============================================================

print("=" * 60)
print("STARTING USPTO-LLM TRAINING")
print("=" * 60)

trainer.train()

# ============================================================
# SAVE
# ============================================================

trainer.save_model(
    CONFIG["output_dir"]
)

tokenizer.save_pretrained(
    CONFIG["output_dir"]
)

print("USPTO-LLM adapter saved")

gc.collect()

torch.cuda.empty_cache()
