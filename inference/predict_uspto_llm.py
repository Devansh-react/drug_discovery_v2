import torch
import pandas as pd
import numpy as np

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
    "uspto_llm_adapter"
)

DATASET_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/datasets/raw/"
    "uspto_llm_clean.csv"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

NUM_BEAMS = 10

TEST_SAMPLES = 20

# ============================================================
# RDKit UTILS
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


def valid_smiles(smiles):

    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None

    except:
        return False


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

print("=" * 70)
print("LOADING USPTO-LLM MODEL")
print("=" * 70)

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

print("Model loaded successfully")

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)

print(f"Dataset size: {len(df)}")

df = df.dropna()

# ============================================================
# EVALUATION
# ============================================================

valid_count = 0
exact_count = 0

tanimoto_scores = []

print("=" * 70)
print("RUNNING EVALUATION")
print("=" * 70)

for idx in range(TEST_SAMPLES):

    row = df.iloc[idx]

    reactants = str(row["reactants"])

    products = str(row["products"])

    conditions = str(
        row["conditions_raw"]
    )

    input_text = (
        f"reaction: "
        f"{reactants} | "
        f"{conditions}"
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

    gt_canon = canonicalize_smiles(
        products
    )

    is_valid = (
        pred_canon is not None
    )

    is_exact = (
        pred_canon == gt_canon
        if is_valid
        else False
    )

    tanimoto = (
        tanimoto_similarity(
            pred_canon,
            gt_canon,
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

    print("\n" + "=" * 70)

    print(f"SAMPLE {idx+1}")

    print("-" * 70)

    print("INPUT:")
    print(input_text)

    print("\nPREDICTION:")
    print(prediction)

    print("\nGROUND TRUTH:")
    print(products)

    print("\nVALID:")
    print(is_valid)

    print("EXACT MATCH:")
    print(is_exact)

    print(
        f"TANIMOTO: "
        f"{tanimoto:.4f}"
    )

# ============================================================
# FINAL METRICS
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

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(
    f"Valid SMILES Rate : "
    f"{valid_rate:.2%}"
)

print(
    f"Exact Match Rate  : "
    f"{exact_rate:.2%}"
)

print(
    f"Average Tanimoto  : "
    f"{avg_tanimoto:.4f}"
)

print("=" * 70)
