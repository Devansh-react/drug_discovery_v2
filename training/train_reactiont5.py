import os
import gc
import json
import random
import warnings
import numpy as np
import pandas as pd
import torch

from typing import Optional
from collections import defaultdict

from datasets import Dataset, DatasetDict

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    set_seed,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

from rdkit.Chem import MolFromSmiles, MolToSmiles

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

CONFIG = {

    "model_name": "google/flan-t5-base",

    "data_path":
    "/Data1/cm_22112025/drug_discovery_v2/datasets/raw/uspto50k_clean.csv",

    "output_dir":
    "/Data1/cm_22112025/drug_discovery_v2/outputs",

    "checkpoint_dir":
    "/Data1/cm_22112025/drug_discovery_v2/checkpoints",

    "max_input_length": 256,
    "max_target_length": 128,

    "batch_size": 16,
    "gradient_accumulation_steps": 2,

    "num_epochs": 5,

    "learning_rate": 1e-4,

    "warmup_steps": 200,

    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,

    "max_samples": 50000,
    "max_heavy_atoms": 80,

    "seed": 42,
}

# =============================================================================
# SYSTEM
# =============================================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_seed(CONFIG["seed"])

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG["seed"])

print("=" * 70)
print("REACTIONT5 TRAINING")
print("=" * 70)

# =============================================================================
# RDKit UTILS
# =============================================================================

def validate_multi_smiles(smiles):

    try:

        if not isinstance(smiles, str):
            return False

        mols = smiles.split(".")

        for m in mols:

            if m.strip():

                mol = MolFromSmiles(m)

                if mol is None:
                    return False

        return True

    except:
        return False


def canonicalize_multi_smiles(smiles):

    try:

        mols = smiles.split(".")

        canonical = []

        for m in mols:

            if m.strip():

                mol = MolFromSmiles(m)

                if mol is None:
                    return None

                canonical.append(
                    MolToSmiles(mol, canonical=True)
                )

        canonical.sort()

        return ".".join(canonical)

    except:
        return None


# =============================================================================
# DATA PROCESSOR
# =============================================================================

class ChemistryProcessor:

    def __init__(self):

        self.stats = defaultdict(int)

    def load(self):

        df = pd.read_csv(CONFIG["data_path"])

        if len(df) > CONFIG["max_samples"]:
            df = df.iloc[:CONFIG["max_samples"]]

        return df

    def parse_reactions(self, df):

        if "rxn_smiles" in df.columns:

            parts = df["rxn_smiles"].str.split(
                ">", expand=True
            )

            df["reactants"] = (
                parts[0].fillna("")
                + "."
                + parts[1].fillna("")
            ).str.strip(".")

            df["products"] = parts[2]

        return df

    def clean(self, df):

        df = self.parse_reactions(df)

        df["reactants"] = df["reactants"].astype(str)
        df["products"] = df["products"].astype(str)

        df = df[
            df["reactants"].apply(
                validate_multi_smiles
            )
        ]

        df = df[
            df["products"].apply(
                validate_multi_smiles
            )
        ]

        df["reactants"] = df[
            "reactants"
        ].apply(canonicalize_multi_smiles)

        df["products"] = df[
            "products"
        ].apply(canonicalize_multi_smiles)

        df = df.dropna()

        df = df.drop_duplicates(
            subset=["reactants", "products"]
        )

        return df

    def create_examples(self, df):

        examples = []

        for _, row in df.iterrows():

            mechanism = (
                row["mechanism"]
                if "mechanism" in row
                else "reaction"
            )

            input_text = (
                f"{mechanism}: "
                f"{row['reactants']}"
            )

            target_text = row["products"]

            examples.append(
                {
                    "input_text": input_text,
                    "target_text": target_text,
                }
            )

        return examples


processor = ChemistryProcessor()

df = processor.load()

df = processor.clean(df)

examples = processor.create_examples(df)

print(f"Examples: {len(examples)}")

# =============================================================================
# SPLITS
# =============================================================================

indices = np.random.permutation(len(examples))

train_end = int(0.85 * len(indices))
val_end = int(0.925 * len(indices))

train_idx = indices[:train_end]
val_idx = indices[train_end:val_end]
test_idx = indices[val_end:]


def make_dataset(idxs):

    return Dataset.from_dict({

        "input_text":
        [examples[i]["input_text"] for i in idxs],

        "target_text":
        [examples[i]["target_text"] for i in idxs],
    })


dataset = DatasetDict({

    "train": make_dataset(train_idx),

    "validation": make_dataset(val_idx),

    "test": make_dataset(test_idx),
})

# =============================================================================
# TOKENIZER
# =============================================================================

tokenizer = AutoTokenizer.from_pretrained(
    CONFIG["model_name"]
)

def tokenize(example):

    model_inputs = tokenizer(
        example["input_text"],
        truncation=True,
        max_length=CONFIG["max_input_length"],
    )

    labels = tokenizer(
        text_target=example["target_text"],
        truncation=True,
        max_length=CONFIG["max_target_length"],
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


tokenized = dataset.map(
    tokenize,
    remove_columns=[
        "input_text",
        "target_text",
    ],
)

# =============================================================================
# MODEL
# =============================================================================

model = AutoModelForSeq2SeqLM.from_pretrained(
    CONFIG["model_name"],
    torch_dtype=torch.bfloat16,
)

lora_config = LoraConfig(

    r=CONFIG["lora_r"],

    lora_alpha=CONFIG["lora_alpha"],

    target_modules=[
        "q",
        "v",
    ],

    lora_dropout=CONFIG["lora_dropout"],

    bias="none",

    task_type=TaskType.SEQ_2_SEQ_LM,
)

model = get_peft_model(
    model,
    lora_config,
)

model.print_trainable_parameters()

# =============================================================================
# COLLATOR
# =============================================================================

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
)

# =============================================================================
# TRAINING ARGS
# =============================================================================

training_args = Seq2SeqTrainingArguments(

    output_dir=CONFIG["checkpoint_dir"],

    num_train_epochs=CONFIG["num_epochs"],

    per_device_train_batch_size=
    CONFIG["batch_size"],

    per_device_eval_batch_size=
    CONFIG["batch_size"],

    gradient_accumulation_steps=
    CONFIG["gradient_accumulation_steps"],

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

    weight_decay=0.01,

    report_to="none",

    remove_unused_columns=True,

    dataloader_num_workers=4,
)

# =============================================================================
# TRAINER
# =============================================================================

trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=tokenized["train"],

    eval_dataset=tokenized["validation"],

    tokenizer=tokenizer,

    data_collator=data_collator,
)

# =============================================================================
# TRAINING
# =============================================================================

print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

trainer.train()

# =============================================================================
# SAVE
# =============================================================================

trainer.save_model(CONFIG["output_dir"])

tokenizer.save_pretrained(
    CONFIG["output_dir"]
)

print("Model saved")

gc.collect()

torch.cuda.empty_cache()
