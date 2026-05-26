# Quick Start Guide

Get up and running with Drug Discovery Reaction Prediction in 5 minutes!

## 1️⃣ Installation (2 minutes)

```bash
# Clone repository
git clone <repo-url>
cd drug_discovery_reaction_prediction

# Create environment
conda create -n reactiont5 python=3.10 -y
conda activate reactiont5

# Install dependencies
pip install -r requirements.txt

# Verify setup
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

## 2️⃣ First Inference (30 seconds)

```bash
cd scripts/inference

# Run quick prediction
python predict.py
```

**Output:**

```
Input:  CCO
Predicted Output: CC(C)O
Confidence: 0.95
Valid: Yes
```

## 3️⃣ Using Specific Models

### A. Mechanistic Predictions

```bash
python predict_mech_uspto.py \
  --input "CC(C)c1ccc(cc1)C(C)C(O)=O" \
  --adapter mech_uspto_adapter
```

### B. Top-K Ranking

```bash
python predict_topk.py \
  --input "CCO" \
  --k 5
```

### C. Batch Processing

```bash
python predict.py \
  --input_csv samples.csv \
  --output_csv results.csv \
  --batch_size 32
```

## 4️⃣ Model Selection

| Task                | Use This                 | Command                     |
| ------------------- | ------------------------ | --------------------------- |
| General predictions | `mech_uspto_adapter`     | `predict_mech_uspto.py`     |
| High accuracy       | `mech_uspto_31k_adapter` | `predict_mech_uspto_31k.py` |
| Robustness          | `mech31k_aug_adapter`    | `predict_mech31k_aug.py`    |
| Reactant ordering   | `ord_adapter`            | `predict_ord.py`            |
| Full USPTO          | `uspto_llm_adapter`      | `predict_uspto_llm.py`      |

## 5️⃣ Common Tasks

### View Results

```bash
# Check last predictions
cat outputs/results/predictions.csv | head -20

# View metrics
cat outputs/results/evaluation_metrics.json | jq
```

### Generate Report

```bash
python report_demo_predictions.py
# Output: outputs/results/report_TIMESTAMP.html
```

### Check Model Info

```bash
# List available adapters
ls models/lora/*/

# Check adapter config
cat models/lora/mech_uspto_adapter/adapter_config.json
```

## 🚀 Next Steps

- **Training**: See [Training Guide](../training/TRAINING.md)
- **Advanced**: Read [Architecture Documentation](ARCHITECTURE.md)
- **Troubleshooting**: Check [FAQ](FAQ.md)
- **Examples**: See `scripts/inference/` directory

## ⚡ Performance Tips

| Scenario         | Tip                                       |
| ---------------- | ----------------------------------------- |
| Slow predictions | Use batch processing with `batch_size=32` |
| Memory issues    | Reduce batch size to 8 or 4               |
| High accuracy    | Use 31K adapter with beam search          |
| Speed            | Use greedy decoding                       |

## 📝 Example: Custom Input

```python
import torch
from transformers import AutoTokenizer
from peft import PeftModel

# Load model
base_model_path = "google/flan-t5-base"
adapter_path = "models/lora/mech_uspto_adapter"

tokenizer = AutoTokenizer.from_pretrained(base_model_path)
model = PeftModel.from_pretrained(
    model_name_or_path=base_model_path,
    model_id=adapter_path
)

# Predict
input_smiles = "CCO"
inputs = tokenizer(input_smiles, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(**inputs, max_length=256)

predictions = tokenizer.batch_decode(outputs, skip_special_tokens=True)
print(f"Input: {input_smiles}")
print(f"Prediction: {predictions[0]}")
```

## 🐛 Troubleshooting

| Issue                                         | Solution                                                |
| --------------------------------------------- | ------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'peft'` | Run `pip install peft`                                  |
| `CUDA out of memory`                          | Reduce batch size or use CPU                            |
| `Model not found`                             | Check `models/lora/` directory exists                   |
| `Invalid SMILES`                              | Validate input with RDKit: `Chem.MolFromSmiles(smiles)` |

## 📞 Getting Help

1. Check existing [Issues](../../issues/)
2. Review [Documentation](../)
3. See training/inference logs in `logs/` and `outputs/logs/`
4. Contact: [Your Email/Contact Info]

---

**Happy Predicting! 🧪**
