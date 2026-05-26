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
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/mech31k_aug_adapter",

    "dataset_path":
    "/Data1/cm_22112025/drug_discovery_v2/datasets/raw/ord_clean.csv",

    "output_dir":
    "/Data1/cm_22112025/drug_discovery_v2/models/lora/ord_adapter",

    "checkpoint_dir":
    "/Data1/cm_22112025/drug_discovery_v2/checkpoints/ord_checkpoints",

    "max_input_length": 256,
    "max_target_length": 128,

    "batch_size": 10,

    "gradient_accumulation_steps": 2,

    "learning_rate": 1e-5,

    "num_epochs": 3,

    "warmup_steps": 500,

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
print("ORD TRAINING")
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

print("Loading ORD dataset...")

df = pd.read_csv(
    CONFIG["dataset_path"]
)

print(f"Original dataset size: {len(df)}")

# ============================================================
# AUTO-DETECT REACTION COLUMN
# ============================================================

possible_columns = [

    "reaction_smiles",
    "ReactionSmiles",
    "rxn_smiles",
    "mapped_reaction_smiles",
    "reaction",
]

reaction_column = None

for col in possible_columns:

    if col in df.columns:

        reaction_column = col

        break

if reaction_column is None:

    raise ValueError(
        f"No reaction column found.\n"
        f"Columns available:\n{df.columns}"
    )

print(
    f"Using reaction column: "
    f"{reaction_column}"
)

# ============================================================
# CLEANING
# ============================================================

df = df.dropna(
    subset=[reaction_column]
)

df[reaction_column] = (
    df[reaction_column]
    .astype(str)
)

df = df[
    df[reaction_column]
    .str.contains(">>")
]

examples = []

print("Processing ORD reactions...")

for _, row in df.iterrows():

    try:

        reaction = row[
            reaction_column
        ]

        reactants, products = reaction.split(
            ">>"
        )

        reactants = remove_atom_mapping(
            reactants
        )

        products = remove_atom_mapping(
            products
        )

        if reactants is None:
            continue

        if products is None:
            continue

        if len(products) > 160:
            continue

        # ====================================================
        # CONDITIONS
        # ====================================================

        condition_parts = []

        for col in df.columns:

            col_lower = col.lower()

            if any(x in col_lower for x in [

                "catalyst",
                "solvent",
                "reagent",
                "temperature",
                "yield",
                "agent",
                "condition",

            ]):

                value = str(row[col]).strip()

                if value != "nan":

                    condition_parts.append(
                        value
                    )

        condition_text = " ; ".join(
            condition_parts[:5]
        )

        if len(condition_text) > 0:

            input_text = (
                f"conditions: "
                f"{condition_text} ; "
                f"reactants: "
                f"{reactants}"
            )

        else:

            input_text = (
                f"reactants: "
                f"{reactants}"
            )

        examples.append({

            "input_text":
            input_text,

            "target_text":
            products,
        })

    except:
        continue

print(
    f"Processed examples: "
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
    "ORD continuation adapter loaded"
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
print("STARTING ORD TRAINING")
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
    "ORD adapter saved"
)

gc.collect()

torch.cuda.empty_cache()
