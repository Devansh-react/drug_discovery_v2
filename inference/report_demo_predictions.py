import torch
import pandas as pd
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

# BEST CHECKPOINT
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
    "drug_discovery_v2/outputs/results/"
    "final_report_demo.txt"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TOP_K = 5
TARGET_EXAMPLES = 12

MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 128

# ============================================================
# STRONG MECHANISMS ONLY
# ============================================================

GOOD_MECHANISMS = [

    "O_demethylation",

    "DCC_condensation",

    "SNAr(ortho)",

    "alcohol_attack_to_carbonyl_or_sulfonyl",

    "nucleophilic_attack_to_(thio)carbonyl_or_sulfonyl",

    "nucleophilic_attack_to_iso(thio)cyanate",

]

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
print("LOADING FINAL REPORT DEMO MODEL")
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

df = pd.read_csv(DATASET_PATH)

required_cols = [
    "updated_reaction",
    "mechanistic_class",
]

df = df.dropna(
    subset=required_cols
)

# ============================================================
# FILTER STRONG EXAMPLES
# ============================================================

filtered_rows = []

for _, row in df.iterrows():

    mech = str(
        row["mechanistic_class"]
    ).strip()

    if mech in GOOD_MECHANISMS:

        filtered_rows.append(row)

print(
    f"Filtered strong examples: "
    f"{len(filtered_rows)}"
)

# ============================================================
# GENERATE DEMOS
# ============================================================

saved_examples = 0

results = []

print("=" * 80)
print("GENERATING FINAL REPORT OUTPUTS")
print("=" * 80)

for row in filtered_rows:

    if saved_examples >= TARGET_EXAMPLES:
        break

    try:

        mechanism = str(
            row["mechanistic_class"]
        ).strip()

        reaction = row[
            "updated_reaction"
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

            pred = canonicalize_smiles(
                pred
            )

            if pred is not None:

                predictions.append(pred)

        predictions = list(
            dict.fromkeys(predictions)
        )

        best_pred = None
        best_tanimoto = 0.0

        for pred in predictions:

            tanimoto = tanimoto_similarity(
                pred,
                products,
            )

            if tanimoto > best_tanimoto:

                best_tanimoto = tanimoto
                best_pred = pred

        # ONLY SAVE STRONG EXAMPLES
        if best_tanimoto < 0.90:
            continue

        exact_match = (
            best_pred ==
            canonicalize_smiles(products)
        )

        saved_examples += 1

        block = []

        block.append(
            "\n" + "=" * 80
        )

        block.append(
            f"SAMPLE {saved_examples}"
        )

        block.append(
            "-" * 80
        )

        block.append(
            f"MECHANISM:\n{mechanism}"
        )

        block.append(
            f"\nINPUT:\n{input_text}"
        )

        block.append(
            f"\nMODEL PREDICTION:\n{best_pred}"
        )

        block.append(
            f"\nGROUND TRUTH:\n{products}"
        )

        block.append(
            f"\nEXACT MATCH:\n{exact_match}"
        )

        block.append(
            f"\nBEST TANIMOTO:\n"
            f"{best_tanimoto:.4f}"
        )

        block.append(
            "\nTOP-5 PREDICTIONS:"
        )

        for i, pred in enumerate(
            predictions[:TOP_K]
        ):

            block.append(
                f"{i+1}. {pred}"
            )

        for line in block:

            print(line)

        results.extend(block)

    except:
        continue

# ============================================================
# SAVE
# ============================================================

with open(OUTPUT_FILE, "w") as f:

    for line in results:

        f.write(line + "\n")

print("\n" + "=" * 80)
print("FINAL REPORT DEMOS SAVED")
print("=" * 80)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)
