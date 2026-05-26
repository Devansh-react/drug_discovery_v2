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
    "mech_uspto_31k_adapter"
)

DATASET_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/datasets/raw/"
    "mech_uspto_31k.csv"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

NUM_BEAMS = 10

TEST_SAMPLES = 50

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


def remove_atom_mapping(smiles):

    try:

        import re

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

print("=" * 80)
print("LOADING MECH-USPTO-31K MODEL")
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

print("Model loaded successfully")

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 80)
print("LOADING DATASET")
print("=" * 80)

df = pd.read_csv(DATASET_PATH)

print(f"Dataset size: {len(df)}")

required_cols = [
    "updated_reaction",
    "mechanistic_class",
]

df = df.dropna(
    subset=required_cols
)

# ============================================================
# PROCESS DATASET
# ============================================================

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

print(
    f"Processed examples: "
    f"{len(examples)}"
)

# ============================================================
# EVALUATION
# ============================================================

valid_count = 0
exact_count = 0

tanimoto_scores = []

mechanism_results = {}

print("=" * 80)
print("RUNNING EVALUATION")
print("=" * 80)

for idx in range(TEST_SAMPLES):

    row = examples[idx]

    mechanism = row["mechanism"]

    reactants = row["reactants"]

    products = row["products"]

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

    if mechanism not in mechanism_results:

        mechanism_results[
            mechanism
        ] = []

    mechanism_results[
        mechanism
    ].append(tanimoto)

    print("\n" + "=" * 80)

    print(f"SAMPLE {idx+1}")

    print("-" * 80)

    print("MECHANISM:")
    print(mechanism)

    print("\nINPUT:")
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

print("\n" + "=" * 80)
print("FINAL RESULTS")
print("=" * 80)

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

print("=" * 80)

# ============================================================
# MECHANISM ANALYSIS
# ============================================================

print("\n")
print("=" * 80)
print("MECHANISM-WISE TANIMOTO")
print("=" * 80)

for mech, scores in mechanism_results.items():

    avg_score = np.mean(scores)

    print(
        f"{mech:<45} "
        f"{avg_score:.4f}"
    )

print("=" * 80)
