# Project Structure Overview

Complete guide to the Drug Discovery Reaction Prediction project structure.

## Directory Hierarchy

```
drug_discovery_reaction_prediction/
│
├── 📁 datasets/
│   ├── 📁 sample_data/                # Sample datasets for quick testing
│   │   └── README.md                  # Sample data documentation
│   └── raw/                            # Raw input data (not tracked)
│       ├── mech_uspto_clean.csv       # Mechanistic USPTO reactions
│       ├── mech_uspto_31k.csv         # 31K mechanistic subset
│       ├── mech31k_aug.csv            # Augmented mechanistic
│       ├── ord_clean.csv              # Order of reactants
│       └── uspto50k_clean.csv         # General USPTO
│
├── 📁 models/
│   ├── 📁 checkpoints/                # Training checkpoints (not tracked)
│   │   └── my_training/
│   │       ├── checkpoint-500/
│   │       └── checkpoint-1000/
│   ├── 📁 lora/                       # Pre-trained LoRA adapters
│   │   ├── mech_uspto_adapter/
│   │   │   ├── adapter_config.json
│   │   │   ├── adapter_model.safetensors
│   │   │   ├── special_tokens_map.json
│   │   │   ├── spiece.model
│   │   │   ├── tokenizer_config.json
│   │   │   └── tokenizer.json
│   │   ├── mech_uspto_31k_adapter/
│   │   ├── mech31k_aug_adapter/
│   │   ├── ord_adapter/
│   │   └── uspto_llm_adapter/
│   └── README.md
│
├── 📁 scripts/
│   ├── 📁 training/                   # Training scripts
│   │   ├── train_mech_uspto.py       # Train mechanistic on USPTO
│   │   ├── train_mech_uspto_31k.py   # Train on 31K dataset
│   │   ├── train_mech31k_aug.py      # Train with augmentation
│   │   ├── train_ord.py               # Train order of reactants
│   │   ├── train_reactiont5.py       # Train ReactionT5 variant
│   │   └── train_uspto_llm.py        # Train on full USPTO
│   │
│   ├── 📁 inference/                  # Inference scripts
│   │   ├── predict.py                 # Main prediction pipeline
│   │   ├── predict_mech_uspto.py     # Mechanistic predictions
│   │   ├── predict_mech_uspto_31k.py # 31K mechanistic predictions
│   │   ├── predict_mech31k_aug.py    # Augmented mechanistic
│   │   ├── predict_ord.py             # Order predictions
│   │   ├── predict_topk.py            # Top-K ranking
│   │   ├── predict_uspto_llm.py      # General USPTO predictions
│   │   └── report_demo_predictions.py # Generate demo reports
│   │
│   └── utils/                         # Utility modules (if any)
│       ├── preprocessing.py
│       ├── metrics.py
│       └── chemistry.py
│
├── 📁 pbs/                            # PBS job submission scripts
│   ├── train_mech_uspto_31k.pbs      # Train 31K mechanistic
│   ├── train_mech31k_aug.pbs         # Train augmented
│   ├── train_ord.pbs                  # Train ORD
│   └── JOBS_README.md                 # Job submission guide
│
├── 📁 outputs/                        # Results and outputs
│   ├── 📁 results/                    # Prediction results (not tracked)
│   │   ├── predictions.csv
│   │   ├── predictions_topk.csv
│   │   ├── evaluation_metrics.json
│   │   └── error_analysis.json
│   ├── 📁 topk/                       # Top-K results (not tracked)
│   │   ├── rank_1_results.csv
│   │   ├── rank_5_results.csv
│   │   └── rank_10_results.csv
│   └── 📁 logs/                       # Output logs (not tracked)
│       ├── inference_20240501_120000.log
│       └── inference_20240501_130000.log
│
├── 📁 docs/                           # Documentation
│   ├── 📁 architecture/               # Architecture documentation
│   │   ├── architecture_diagram.svg   # System architecture diagram
│   │   ├── ARCHITECTURE.md            # Detailed architecture guide
│   │   ├── data_flow.md               # Data flow diagrams
│   │   └── component_interaction.md   # Component interaction guide
│   ├── 📁 report/                     # Final reports and analysis
│   │   ├── final_report_demo.txt
│   │   ├── results_analysis.md
│   │   └── figures/
│   ├── 📁 ppt/                        # Presentations
│   │   └── project_presentation.pptx
│   ├── 📁 screenshots/                # UI/result screenshots
│   │   └── example_output.png
│   ├── QUICKSTART.md                  # Quick start guide (5 min)
│   ├── TRAINING.md                    # Complete training guide
│   ├── CONFIG_REFERENCE.md            # Configuration reference
│   ├── INSTALLATION.md                # Installation guide
│   ├── FAQ.md                         # Frequently asked questions
│   ├── TROUBLESHOOTING.md             # Troubleshooting guide
│   └── API.md                         # API reference
│
├── 📁 logs/                           # Training logs
│   ├── train/                         # Training logs (not tracked)
│   │   ├── mech_uspto_train.log
│   │   ├── mech_uspto_31k_train.log
│   │   └── mech31k_aug_train.log
│   └── README.md
│
├── 📋 README.md                       # Main project README
├── 📋 requirements.txt                # Python dependencies
├── 📋 LICENSE                         # MIT License
├── 📋 .gitignore                      # Git ignore rules
├── 📋 setup.py                        # Package setup (optional)
└── 📋 CHANGELOG.md                    # Version history

```

## File Types & Purposes

### Python Scripts (`.py`)

| Location             | Type      | Purpose                              |
| -------------------- | --------- | ------------------------------------ |
| `scripts/training/`  | Training  | Fine-tune models on datasets         |
| `scripts/inference/` | Inference | Make predictions with trained models |
| `scripts/utils/`     | Utility   | Helper functions and modules         |

### Configuration Files

| File                    | Purpose                     |
| ----------------------- | --------------------------- |
| `requirements.txt`      | Python package dependencies |
| `adapter_config.json`   | LoRA adapter configuration  |
| `tokenizer_config.json` | Tokenizer settings          |
| `pbs/*.pbs`             | HPC job submission          |

### Data Files

| Location           | Format   | Content               |
| ------------------ | -------- | --------------------- |
| `datasets/raw/`    | CSV      | Raw training data     |
| `outputs/results/` | CSV/JSON | Prediction results    |
| `outputs/topk/`    | CSV      | Top-K ranking results |

### Documentation Files

| File                  | Content               |
| --------------------- | --------------------- |
| `README.md`           | Project overview      |
| `QUICKSTART.md`       | 5-minute quick start  |
| `TRAINING.md`         | Training guide        |
| `CONFIG_REFERENCE.md` | Configuration options |
| `ARCHITECTURE.md`     | System architecture   |

### Model Files (Not tracked in git)

| Directory             | Format        | Content              |
| --------------------- | ------------- | -------------------- |
| `models/lora/*/`      | `safetensors` | Trained adapters     |
| `models/checkpoints/` | Various       | Training checkpoints |

## Working with Specific Directories

### 1. Training a New Model

**Required files:**

- Training dataset: `datasets/raw/my_data.csv`
- Training script: `scripts/training/train_my_model.py`
- Configuration: Edit CONFIG in script

**Output files:**

- Checkpoints: `models/checkpoints/my_training/`
- Logs: `logs/train/my_training.log`

**Step-by-step:**

```bash
# 1. Prepare data
cp my_data.csv datasets/raw/

# 2. Edit training script config
vim scripts/training/train_mech_uspto.py

# 3. Run training
python scripts/training/train_mech_uspto.py

# 4. Check logs
tail logs/train/mech_uspto_train.log

# 5. Deploy best model
cp -r models/checkpoints/best models/lora/my_adapter
```

### 2. Running Inference

**Required files:**

- Adapter model: `models/lora/mech_uspto_adapter/`
- Inference script: `scripts/inference/predict.py`

**Output files:**

- Predictions: `outputs/results/predictions.csv`
- Logs: `outputs/logs/inference_*.log`

**Step-by-step:**

```bash
cd scripts/inference
python predict.py \
  --adapter mech_uspto_adapter \
  --input "CCO" \
  --output ../../outputs/results/predictions.csv
```

### 3. Managing Data

**Location:** `datasets/`

```
datasets/
├── sample_data/              # For quick testing
│   └── *.csv                 # Small sample files
├── raw/                      # Raw data (large, not tracked)
│   └── *.csv                 # Full training datasets
└── processed/                # Processed data (optional)
    └── *.parquet            # Converted formats
```

**Adding new datasets:**

```bash
# 1. Place in datasets/raw/
cp my_reactions.csv datasets/raw/

# 2. Reference in training script
CONFIG = {
    "dataset_path": "datasets/raw/my_reactions.csv",
}

# 3. Run training
python scripts/training/train_mech_uspto.py
```

### 4. Managing Models

**Location:** `models/`

```
models/
├── lora/                     # Pre-trained adapters (tracked)
│   ├── mech_uspto_adapter/
│   ├── mech_uspto_31k_adapter/
│   └── custom_adapter/
└── checkpoints/              # Training checkpoints (not tracked)
    ├── training_1/
    ├── training_2/
    └── best_model/
```

**Deploying new model:**

```bash
# 1. After training completes
# 2. Find best checkpoint
ls models/checkpoints/training_1/

# 3. Move to lora directory
cp -r models/checkpoints/training_1/checkpoint-best \
    models/lora/my_new_adapter

# 4. Use in inference
python scripts/inference/predict.py \
  --adapter my_new_adapter
```

### 5. Viewing Results

**Location:** `outputs/`

```
outputs/
├── results/                  # CSV/JSON results
│   ├── predictions.csv      # Main predictions
│   └── metrics.json         # Evaluation metrics
├── topk/                    # Top-K results
│   └── rank_*.csv
└── logs/                    # Execution logs
    └── inference_*.log
```

**Viewing results:**

```bash
# View predictions
head -20 outputs/results/predictions.csv

# View metrics
cat outputs/results/evaluation_metrics.json | jq

# View logs
tail -f outputs/logs/inference_*.log
```

## Git Configuration

### Tracked (in repository)

- ✅ Source code (`.py`)
- ✅ Documentation (`.md`)
- ✅ Configuration (`.json`, `.pbs`)
- ✅ Adapter models (`models/lora/`)
- ✅ Small sample data

### Not Tracked (in `.gitignore`)

- ❌ Large data files (`datasets/raw/*.csv`)
- ❌ Training checkpoints (`models/checkpoints/`)
- ❌ Output results (`outputs/`)
- ❌ Training logs (`logs/`)
- ❌ Python cache (`__pycache__/`)
- ❌ Virtual environment (`venv/`)

## Quick Reference

### I want to...

**...add training data**
→ Place CSV in `datasets/raw/`

**...run training**
→ Use script in `scripts/training/`

**...run inference**
→ Use script in `scripts/inference/`

**...view results**
→ Check `outputs/results/`

**...submit HPC job**
→ Edit and use `.pbs` file in `pbs/`

**...read documentation**
→ Start with `README.md`, then check `docs/`

**...troubleshoot**
→ Check `logs/train/` or `outputs/logs/`

**...understand architecture**
→ See `docs/architecture/`

---

**Last Updated**: May 2024  
**Version**: 1.0
