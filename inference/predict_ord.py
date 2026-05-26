import torch
import pandas as pd
import numpy as np
import re

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

from peft import PeftModel

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import TanimotoSimilarity

# ============================================================
# CONFIG
# ============================================================

BASE_MODEL = "google/flan-t5-base"

ADAPTER_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/models/lora/"
    "ord_adapter"
)

DATASET_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/datasets/raw/"
    "ord_clean.csv"
)

OUTPUT_FILE = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/outputs/results/"
    "ord_results.txt"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TEST_SAMPLES = 100

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

NUM_BEAMS = 10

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


def tanimoto_similarity(smiles1, smiles2):

    try:

        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)

        if mol1 is None or mol2 is None:
            return 0.0

        fp1 = AllChem.GetMorganFingerprintAsBitVect(
            mol1,
            2,
            nBits=2048,
        )

        fp2 = AllChem.GetMorganFingerprintAsBitVect(
            mol2,
            2,
            nBits=2048,
        )

        return TanimotoSimilarity(
            fp1,
            fp2,
        )

    except:
        return 0.0

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 80)
print("LOADING ORD MODEL")
print("=" * 80)

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

base_model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)

model = model.to(DEVICE)

model.eval()

print(f"Running on: {DEVICE}")

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 80)
print("LOADING ORD DATASET")
print("=" * 80)

df = pd.read_csv(DATASET_PATH)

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

print(f"Using reaction column: {reaction_column}")

df = df.dropna(
    subset=[reaction_column]
)

examples = []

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

            "products":
            products,
        })

    except:
        continue

print(
    f"Processed examples: "
    f"{len(examples)}"
)

# ============================================================
# METRICS
# ============================================================

valid_count = 0
exact_count = 0

tanimoto_scores = []

output_lines = []

# ============================================================
# EVALUATION
# ============================================================

print("=" * 80)
print("RUNNING ORD EVALUATION")
print("=" * 80)

for idx in range(TEST_SAMPLES):

    row = examples[idx]

    input_text = row["input_text"]

    ground_truth = canonicalize_smiles(
        row["products"]
    )

    inputs = tokenizer(

        input_text,

        return_tensors="pt",

        truncation=True,

        max_length=MAX_INPUT_LENGTH,

    ).to(DEVICE)

    with torch.no_grad():

        outputs = model.generate(

            **inputs,

            max_new_tokens=
            MAX_NEW_TOKENS,

            num_beams=
            NUM_BEAMS,

            early_stopping=True,

            do_sample=False,
        )

    prediction = tokenizer.decode(

        outputs[0],

        skip_special_tokens=True,

    ).strip()

    pred_canon = canonicalize_smiles(
        prediction
    )

    is_valid = (
        pred_canon is not None
    )

    is_exact = (
        pred_canon == ground_truth
        if is_valid
        else False
    )

    tanimoto = (
        tanimoto_similarity(
            pred_canon,
            ground_truth,
        )
        if is_valid
        else 0.0
    )

    if is_valid:
        valid_count += 1

    if is_exact:
        exact_count += 1

    tanimoto_scores.append(
        tanimoto
    )

    print("\n" + "=" * 80)

    print(f"SAMPLE {idx+1}")

    print("-" * 80)

    print("\nINPUT:")
    print(input_text)

    print("\nPREDICTION:")
    print(prediction)

    print("\nGROUND TRUTH:")
    print(row["products"])

    print("\nVALID:")
    print(is_valid)

    print("EXACT MATCH:")
    print(is_exact)

    print(
        f"TANIMOTO: "
        f"{tanimoto:.4f}"
    )

    output_lines.append(
        f"\nSAMPLE {idx+1}"
    )

    output_lines.append(
        f"INPUT: {input_text}"
    )

    output_lines.append(
        f"PREDICTION: {prediction}"
    )

    output_lines.append(
        f"GROUND TRUTH: {row['products']}"
    )

    output_lines.append(
        f"VALID: {is_valid}"
    )

    output_lines.append(
        f"EXACT MATCH: {is_exact}"
    )

    output_lines.append(
        f"TANIMOTO: {tanimoto:.4f}"
    )

# ============================================================
# FINAL RESULTS
# ============================================================

valid_rate = (
    valid_count / TEST_SAMPLES
)

exact_rate = (
    exact_count / TEST_SAMPLES
)

avg_tanimoto = np.mean(
    tanimoto_scores
)

summary = []

summary.append("\n" + "=" * 80)
summary.append("FINAL ORD RESULTS")
summary.append("=" * 80)

summary.append(
    f"Valid SMILES Rate : {valid_rate:.2%}"
)

summary.append(
    f"Exact Match Rate  : {exact_rate:.2%}"
)

summary.append(
    f"Average Tanimoto  : {avg_tanimoto:.4f}"
)

summary.append("=" * 80)

for line in summary:
    print(line)

with open(OUTPUT_FILE, "w") as f:

    for line in summary:
        f.write(line + "\n")

    for line in output_lines:
        f.write(line + "\n")

print(f"\nResults saved to:\n{OUTPUT_FILE}")
