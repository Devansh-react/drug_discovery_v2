import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

from peft import PeftModel

from rdkit.Chem import (
    MolFromSmiles,
    MolToSmiles,
)

# ============================================================
# CONFIG
# ============================================================

BASE_MODEL = "google/flan-t5-base"

ADAPTER_PATH = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/outputs"
)

TEST_DATASET = (
    "/Data1/cm_22112025/"
    "drug_discovery_v2/datasets/raw/"
    "uspto50k_clean.csv"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

# ============================================================
# RDKit UTILS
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


def valid_smiles(smiles):

    try:
        return MolFromSmiles(smiles) is not None

    except:
        return False

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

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

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv(TEST_DATASET)

print(f"Dataset size: {len(df)}")

# ============================================================
# PARSE DATASET
# ============================================================

if "rxn_smiles" in df.columns:

    parts = df["rxn_smiles"].str.split(
        ">",
        expand=True,
    )

    df["reactants"] = (
        parts[0].fillna("")
        + "."
        + parts[1].fillna("")
    ).str.strip(".")

    df["products"] = parts[2]

# ============================================================
# TEST SAMPLES
# ============================================================

TEST_SAMPLES = 10

correct = 0
valid = 0

print("=" * 60)
print("RUNNING PREDICTIONS")
print("=" * 60)

for idx in range(TEST_SAMPLES):

    reactants = str(
        df.iloc[idx]["reactants"]
    )

    actual = str(
        df.iloc[idx]["products"]
    )

    mechanism = (
        str(df.iloc[idx]["mechanism"])
        if "mechanism" in df.columns
        else "reaction"
    )

    input_text = (
        f"{mechanism}: {reactants}"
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

            max_new_tokens=MAX_NEW_TOKENS,

            num_beams=5,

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

    actual_canon = canonicalize_smiles(
        actual
    )

    is_valid = (
        pred_canon is not None
    )

    is_exact = (
        pred_canon == actual_canon
        if is_valid
        else False
    )

    if is_valid:
        valid += 1

    if is_exact:
        correct += 1

    print("\n" + "=" * 60)

    print(f"SAMPLE {idx+1}")

    print("-" * 60)

    print(f"INPUT:")
    print(input_text)

    print("\nPREDICTION:")
    print(prediction)

    print("\nGROUND TRUTH:")
    print(actual)

    print("\nVALID:")
    print(is_valid)

    print("EXACT MATCH:")
    print(is_exact)

# ============================================================
# FINAL METRICS
# ============================================================

valid_rate = valid / TEST_SAMPLES
exact_rate = correct / TEST_SAMPLES

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Valid SMILES Rate : {valid_rate:.2%}")
print(f"Exact Match Rate  : {exact_rate:.2%}")

print("=" * 60)
