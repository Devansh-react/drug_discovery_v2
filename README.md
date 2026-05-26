# Drug Discovery Reaction Prediction

A comprehensive deep learning framework for predicting chemical reaction mechanisms and products using fine-tuned transformer models with parameter-efficient adaptation (LoRA).

## 📋 Overview

This project implements advanced reaction prediction models based on FLAN-T5 architecture, trained on USPTO datasets with specialized adapters for different reaction types. The system is designed to predict:

- **Mechanistic reactions** from USPTO dataset
- **Augmented mechanistic reactions** with data augmentation techniques
- **Order of reactants** (ORD) predictions
- **Top-K reaction products** ranking
- **USPTO LLM predictions** for general USPTO reactions

## ✨ Key Features

- 🧠 **Multiple Specialized Models**: Separate adapters for different reaction prediction tasks
- ⚡ **Parameter-Efficient Fine-tuning**: Using LoRA (Low-Rank Adaptation) for efficient training
- 🔧 **Production-Ready**: Optimized inference and training pipelines
- 📊 **Comprehensive Evaluation**: Built-in metrics for reaction accuracy (BLEU, ROUGE, etc.)
- 🐍 **Chemistry Integration**: RDKit integration for molecular validation
- 📈 **Distributed Training**: PBS job scheduling support for HPC environments
- 🎯 **Flexible Inference**: Multiple inference modes for different use cases

## 🏗️ Project Structure

```
drug_discovery_reaction_prediction/
│
├── datasets/                          # Data storage
│   └── sample_data/                   # Sample datasets for testing
│
├── models/                            # Model storage
│   ├── checkpoints/                   # Training checkpoints
│   └── lora/                          # Trained LoRA adapters
│       ├── mech_uspto_adapter/
│       ├── mech_uspto_31k_adapter/
│       ├── mech31k_aug_adapter/
│       └── ...
│
├── scripts/                           # Core scripts
│   ├── training/                      # Training scripts
│   │   ├── train_mech_uspto.py
│   │   ├── train_mech_uspto_31k.py
│   │   ├── train_mech31k_aug.py
│   │   ├── train_ord.py
│   │   ├── train_reactiont5.py
│   │   └── train_uspto_llm.py
│   │
│   └── inference/                     # Inference scripts
│       ├── predict.py
│       ├── predict_mech_uspto.py
│       ├── predict_mech_uspto_31k.py
│       ├── predict_mech31k_aug.py
│       ├── predict_ord.py
│       ├── predict_topk.py
│       ├── predict_uspto_llm.py
│       └── report_demo_predictions.py
│
├── pbs/                               # PBS job submission scripts
│   ├── train_mech_uspto_31k.pbs
│   ├── train_mech31k_aug.pbs
│   └── train_ord.pbs
│
├── outputs/                           # Results and outputs
│   ├── results/                       # Prediction results
│   ├── topk/                          # Top-K results
│   └── logs/                          # Output logs
│
├── docs/                              # Documentation
│   ├── architecture/                  # Architecture diagrams (SVG, PNG)
│   ├── report/                        # Final reports and analysis
│   ├── ppt/                           # Presentations
│   └── screenshots/                   # UI/result screenshots
│
├── logs/                              # Training logs
│   └── train/                         # Training log files
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── LICENSE                            # License information
└── .gitignore                         # Git ignore rules
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- conda (recommended)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd drug_discovery_reaction_prediction
```

2. **Create conda environment**
```bash
conda create -n reactiont5 python=3.10
conda activate reactiont5
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify installation**
```bash
python -c "import torch; import transformers; import rdkit; print('All dependencies installed!')"
```

## 📦 Dependencies

Key dependencies include:
- **PyTorch** (2.5.1): Deep learning framework
- **Transformers**: Hugging Face transformer models
- **PEFT**: Parameter-Efficient Fine-Tuning (LoRA)
- **Accelerate**: Distributed training
- **RDKit**: Chemistry operations
- **Datasets**: Dataset handling
- **Scikit-learn**: Machine learning utilities
- **Pandas/NumPy**: Data manipulation

See `requirements.txt` for complete list.

## 🚀 Quick Start

### Training a Model

```bash
# Train mechanistic USPTO model
python scripts/training/train_mech_uspto.py

# Train with 31K dataset
python scripts/training/train_mech_uspto_31k.py

# Train with data augmentation
python scripts/training/train_mech31k_aug.py
```

### Using PBS for HPC

```bash
# Submit training job to cluster
qsub pbs/train_mech_uspto_31k.pbs

# Check job status
qstat

# View logs
tail -f logs/train/mech_uspto_31k_train.log
```

### Running Inference

```bash
# Basic predictions
python scripts/inference/predict.py

# Mechanistic predictions
python scripts/inference/predict_mech_uspto.py

# Top-K predictions
python scripts/inference/predict_topk.py

# Generate report
python scripts/inference/report_demo_predictions.py
```

## 🤖 Model Architecture

### Base Architecture
```
Input (SMILES/Text)
    ↓
Tokenizer (SentencePiece)
    ↓
FLAN-T5 Base Encoder/Decoder
    ↓
LoRA Adapters (Specialized)
    ↓
Output (Predicted Reactions)
    ↓
RDKit Validation
```

### Models Available

| Model | Purpose | Dataset | Size |
|-------|---------|---------|------|
| `mech_uspto_adapter` | Basic mechanistic predictions | USPTO | 100M |
| `mech_uspto_31k_adapter` | Mechanistic on 31K dataset | USPTO-31K | 100M |
| `mech31k_aug_adapter` | Augmented mechanistic | USPTO-31K + Aug | 100M |
| `ord_adapter` | Order of reactants | ORD Dataset | 100M |
| `uspto_llm_adapter` | General USPTO reactions | USPTO Full | 100M |

## 📊 Training Configuration

### Key Hyperparameters
- **Base Model**: google/flan-t5-base
- **Learning Rate**: 2e-4
- **Batch Size**: 8-16
- **Epochs**: 3-5
- **LoRA rank**: 8
- **LoRA alpha**: 16
- **Optimizer**: AdamW

### Dataset Details

```
Training datasets:
├── mech_uspto_clean.csv       # ~50K mechanistic reactions
├── mech_uspto_31k.csv         # ~31K mechanistic reactions
├── mech31k_aug.csv            # ~31K + augmented reactions
├── ord_clean.csv              # ~100K ORD reactions
└── uspto50k_clean.csv         # ~50K general USPTO
```

## 🧪 Inference & Evaluation

### Supported Metrics
- **BLEU Score**: Measures n-gram overlap
- **ROUGE Score**: Recall-oriented metric
- **Exact Match**: Exact string matching
- **RDKit Validation**: Chemical validity check

### Example Evaluation
```python
from transformers import AutoTokenizer
from peft import PeftModel

# Load model
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = PeftModel.from_pretrained(
    model_name_or_path="google/flan-t5-base",
    model_id="./models/lora/mech_uspto_adapter"
)

# Predict
inputs = tokenizer("CC(C)Cc1ccc(cc1)C(C)C(O)=O", return_tensors="pt")
outputs = model.generate(**inputs, max_length=256)
predictions = tokenizer.batch_decode(outputs, skip_special_tokens=True)
print(predictions)
```

## 📁 Output Structure

### Results Directory
```
outputs/
├── results/
│   ├── mech_predictions.csv
│   ├── topk_predictions.csv
│   └── evaluation_metrics.json
├── topk/
│   ├── rank_1_results.csv
│   ├── rank_5_results.csv
│   └── rank_10_results.csv
└── logs/
    └── prediction_*.log
```

## 🔍 Project Files Reference

### Key Training Scripts
- `train_mech_uspto.py` - Mechanistic USPTO training
- `train_mech_uspto_31k.py` - 31K mechanistic training
- `train_mech31k_aug.py` - Augmented mechanistic training
- `train_ord.py` - Order of reactants training
- `train_reactiont5.py` - ReactionT5 model training
- `train_uspto_llm.py` - General USPTO training

### Key Inference Scripts
- `predict.py` - Main prediction pipeline
- `predict_mech_*.py` - Mechanistic-specific predictions
- `predict_ord.py` - ORD predictions
- `predict_topk.py` - Top-K ranking
- `report_demo_predictions.py` - Demo report generation

### PBS Scripts
Located in `pbs/`:
- Job submission for HPC clusters
- 48-hour walltime configuration
- GPU resource allocation
- Conda environment activation

## 🛠️ Configuration

Edit the CONFIG dictionary in any training/inference script:

```python
CONFIG = {
    "base_model": "google/flan-t5-base",
    "adapter_path": "./models/lora/mech_uspto_adapter",
    "dataset_path": "./datasets/mech_uspto_clean.csv",
    "output_dir": "./models/checkpoints",
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": 8,
}
```

## 📈 Performance Metrics

Models are evaluated on:
- **Accuracy**: Exact match percentage
- **BLEU Score**: 0.1-0.8 range typical
- **ROUGE Score**: 0.3-0.9 range typical
- **Chemical Validity**: % valid SMILES output

## 🤝 Contributing

Contributions are welcome! Please:
1. Create a feature branch
2. Make changes following project structure
3. Test with sample data
4. Submit pull request

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## 📞 Support & Issues

For issues, questions, or suggestions:
- Check existing documentation in `docs/`
- Review training logs in `logs/train/`
- Inspect output results in `outputs/`

## 🔗 References

- **FLAN-T5**: [Google Research](https://huggingface.co/google/flan-t5-base)
- **PEFT/LoRA**: [Hugging Face PEFT](https://huggingface.co/docs/peft)
- **RDKit**: [RDKit Documentation](https://rdkit.org/)
- **Transformers**: [Hugging Face Transformers](https://huggingface.co/transformers/)

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@software{drug_discovery_2024,
  title={Drug Discovery Reaction Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/drug_discovery_reaction_prediction}
}
```

---

**Last Updated**: May 2024  
**Version**: 1.0.0  
**Status**: Active Development
