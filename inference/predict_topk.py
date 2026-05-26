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
    "mech31k_aug_adapter"
)

DATASET_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/datasets/raw/"
    "mech_uspto_31k.csv"
)

OUTPUT_FILE = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/outputs/topk/"
    "topk_results.txt"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TEST_SAMPLES = 100

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

TOP_K = 10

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
print("LOADING TOP-K MODEL")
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

print(f"Running on device: {DEVICE}")

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(DATASET_PATH)

required_cols = [
    "updated_reaction",
    "mechanistic_class",
]

df = df.dropna(
    subset=required_cols
)

examples = []

for _, row in df.iterrows():

    try:

        reaction = row[
            "updated_reaction"
        ]

        mechanism = row[
            "mechanistic_class"
        ].strip()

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

        examples.append({

            "mechanism":
            mechanism,

            "reactants":
            reactants,

            "products":
            products,
        })

    except:
        continue

# ============================================================
# METRICS
# ============================================================

top1_correct = 0
top3_correct = 0
top5_correct = 0
top10_correct = 0

avg_best_tanimoto = []

output_lines = []

# ============================================================
# EVALUATION
# ============================================================

print("=" * 80)
print("RUNNING TOP-K EVALUATION")
print("=" * 80)

for idx in range(TEST_SAMPLES):

    row = examples[idx]

    mechanism = row["mechanism"]

    reactants = row["reactants"]

    ground_truth = canonicalize_smiles(
        row["products"]
    )

    input_text = (
        f"{mechanism}: "
        f"{reactants}"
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

            num_beams=TOP_K,

            num_return_sequences=TOP_K,

            early_stopping=True,

            do_sample=False,
        )

    predictions = []

    for out in outputs:

        pred = tokenizer.decode(

            out,

            skip_special_tokens=True,

        ).strip()

        pred = canonicalize_smiles(pred)

        if pred is not None:
            predictions.append(pred)

    predictions = list(dict.fromkeys(predictions))

    exact_matches = []

    tanimoto_scores = []

    for pred in predictions:

        exact = (
            pred == ground_truth
        )

        exact_matches.append(exact)

        tanimoto = tanimoto_similarity(
            pred,
            ground_truth,
        )

        tanimoto_scores.append(
            tanimoto
        )

    best_tanimoto = (
        max(tanimoto_scores)
        if tanimoto_scores
        else 0.0
    )

    avg_best_tanimoto.append(
        best_tanimoto
    )

    # ========================================================
    # TOP-K METRICS
    # ========================================================

    if len(exact_matches) >= 1:

        if any(exact_matches[:1]):
            top1_correct += 1

    if len(exact_matches) >= 3:

        if any(exact_matches[:3]):
            top3_correct += 1

    if len(exact_matches) >= 5:

        if any(exact_matches[:5]):
            top5_correct += 1

    if len(exact_matches) >= 10:

        if any(exact_matches[:10]):
            top10_correct += 1

    # ========================================================
    # OUTPUT
    # ========================================================

    output_lines.append(
        f"\nSAMPLE {idx+1}"
    )

    output_lines.append(
        f"MECHANISM: {mechanism}"
    )

    output_lines.append(
        f"INPUT: {input_text}"
    )

    output_lines.append(
        f"GROUND TRUTH: {ground_truth}"
    )

    output_lines.append(
        f"BEST TANIMOTO: {best_tanimoto:.4f}"
    )

    output_lines.append(
        "TOP PREDICTIONS:"
    )

    for i, pred in enumerate(predictions):

        output_lines.append(
            f"{i+1}. {pred}"
        )

# ============================================================
# FINAL RESULTS
# ============================================================

top1 = top1_correct / TEST_SAMPLES
top3 = top3_correct / TEST_SAMPLES
top5 = top5_correct / TEST_SAMPLES
top10 = top10_correct / TEST_SAMPLES

avg_tanimoto = np.mean(
    avg_best_tanimoto
)

summary = []

summary.append("\n" + "=" * 80)
summary.append("FINAL TOP-K RESULTS")
summary.append("=" * 80)

summary.append(
    f"Top-1 Accuracy  : {top1:.2%}"
)

summary.append(
    f"Top-3 Accuracy  : {top3:.2%}"
)

summary.append(
    f"Top-5 Accuracy  : {top5:.2%}"
)

summary.append(
    f"Top-10 Accuracy : {top10:.2%}"
)

summary.append(
    f"Best Tanimoto   : {avg_tanimoto:.4f}"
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
