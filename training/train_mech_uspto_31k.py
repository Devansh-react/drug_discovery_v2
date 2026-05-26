import os
import gc
import re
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

from peft import PeftModel

from rdkit import Chem

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

CONFIG = {

    "base_model":
    "google/flan-t5-base",

    "adapter_path":
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/mech_uspto_adapter",

    "dataset_path":
    "/Data1/cm_22112025/drug_discovery_v2/datasets/raw/mech_uspto_31k.csv",

    "output_dir":
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/mech_uspto_31k_adapter",

    "checkpoint_dir":
    "/Data1/cm_22112025/drug_discovery_v2/checkpoints/mech_uspto_31k",

    "max_input_length": 256,
    "max_target_length": 128,

    "batch_size": 12,

    "gradient_accumulation_steps": 2,

    "learning_rate": 2e-5,

    "num_epochs": 4,

    "warmup_steps": 300,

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

print("=" * 80)
print("MECH-USPTO-31K TRAINING")
print("=" * 80)

# ============================================================
# RDKit
# ============================================================

def canonicalize_smiles(smiles):

    try:

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        return Chem.MolToSmiles(
            mol,
            canonical=True,
        )

    except:
        return None


def remove_atom_mapping(smiles):

    try:

        smiles = re.sub(
            r":\d+",
            "",
            smiles,
        )

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        return Chem.MolToSmiles(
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

print(f"Original dataset size: {len(df)}")

# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_cols = [

    "updated_reaction",

    "mechanistic_class",
]

df = df.dropna(
    subset=required_cols
)

# ============================================================
# CLEANING
# ============================================================

df["updated_reaction"] = (
    df["updated_reaction"]
    .astype(str)
)

df["mechanistic_class"] = (
    df["mechanistic_class"]
    .astype(str)
)

df = df[
    df["updated_reaction"]
    .str.contains(">>")
]

reactants = []
products = []
mechanisms = []

print("Processing reactions...")

for _, row in df.iterrows():

    try:

        reaction = row[
            "updated_reaction"
        ]

        mechanism = row[
            "mechanistic_class"
        ].strip()

        left, right = reaction.split(
            ">>"
        )

        left = remove_atom_mapping(
            left
        )

        right = remove_atom_mapping(
            right
        )

        if left is None:
            continue

        if right is None:
            continue

        if len(right) > 160:
            continue

        reactants.append(left)

        products.append(right)

        mechanisms.append(mechanism)

    except:
        continue

# ============================================================
# BUILD CLEAN DATAFRAME
# ============================================================

clean_df = pd.DataFrame({

    "reactants":
    reactants,

    "products":
    products,

    "mechanistic_class":
    mechanisms,
})

clean_df = clean_df.drop_duplicates()

clean_df = clean_df.dropna()

print(
    f"Cleaned dataset size: "
    f"{len(clean_df)}"
)

# ============================================================
# BUILD EXAMPLES
# ============================================================

examples = []

for _, row in clean_df.iterrows():

    mechanism = row[
        "mechanistic_class"
    ]

    reactants = row[
        "reactants"
    ]

    products = row[
        "products"
    ]

    input_text = (
        f"{mechanism}: "
        f"{reactants}"
    )

    target_text = products

    examples.append({

        "input_text":
        input_text,

        "target_text":
        target_text,
    })

print(
    f"Training examples: "
    f"{len(examples)}"
)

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

print(
    "Mechanistic adapter loaded"
)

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

        generation_num_beams=10,

        lr_scheduler_type="cosine",

        weight_decay=0.01,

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

print("=" * 80)
print("STARTING MECH-USPTO-31K TRAINING")
print("=" * 80)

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

print(
    "MECH-USPTO-31K adapter saved"
)

gc.collect()

torch.cuda.empty_cache()