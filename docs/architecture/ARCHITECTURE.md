# Architecture Documentation

## System Overview

The Drug Discovery Reaction Prediction system is built on a modular architecture that combines state-of-the-art transformer models with parameter-efficient fine-tuning techniques. This document provides a comprehensive overview of the system architecture, data flow, and component interactions.

## High-Level Architecture

```
Data Input Layer
        ↓
Preprocessing Layer (Tokenization, Cleaning, Validation)
        ↓
Base Model Layer (FLAN-T5 Base - 100M parameters)
        ↓
LoRA Adapter Layer (Specialized adapters per task)
        ↓
Training/Inference Pipeline
        ↓
Output Layer (Results, Metrics, Logs)
```

## Component Details

### 1. Data Input Layer

#### Supported Input Formats

- **SMILES Strings**: Standard molecule representation
- **CSV Files**: Tabular data with reaction pairs
- **Hugging Face Datasets**: Native dataset format

#### Datasets Available

| Dataset     | Size            | Type        | Purpose                 |
| ----------- | --------------- | ----------- | ----------------------- |
| USPTO (50K) | ~50K reactions  | Mechanistic | General training        |
| USPTO (31K) | ~31K reactions  | Mechanistic | Focused training        |
| USPTO + Aug | ~60K reactions  | Augmented   | Improved generalization |
| ORD         | ~100K reactions | Order-aware | Reactant ordering       |
| USPTO LLM   | Full dataset    | General     | Comprehensive           |

### 2. Preprocessing Layer

#### Tokenization

- **Tokenizer**: SentencePiece (learned from corpus)
- **Vocabulary Size**: ~32K tokens
- **Sequence Length**: Up to 512 tokens
- **Special Tokens**: [CLS], [SEP], [PAD], [UNK], [MASK]

#### Data Cleaning

- **SMILES Validation**: RDKit canonical SMILES
- **Duplicate Removal**: Exact match deduplication
- **Missing Values**: Filtered out
- **Outlier Detection**: Sequence length filtering

#### Train/Test Split

- **Ratio**: 80/20 (train/test)
- **Validation**: 10% of training data
- **Stratification**: By reaction type when applicable

### 3. Base Model: FLAN-T5

#### Model Specifications

- **Architecture**: Encoder-Decoder Transformer
- **Size**: Base variant (100M parameters)
- **Training Data**: 2 trillion tokens (diverse text corpora)
- **Context Window**: 512 tokens

#### Key Components

```
Input Embeddings
    ↓
Encoder Stack (12 layers)
    ├── Multi-head Self-Attention (8 heads)
    ├── Feed-Forward Networks
    └── Layer Normalization
    ↓
Cross-Attention Bridge
    ↓
Decoder Stack (12 layers)
    ├── Multi-head Self-Attention
    ├── Multi-head Cross-Attention
    ├── Feed-Forward Networks
    └── Layer Normalization
    ↓
Output Projection
    ↓
Softmax Over Vocabulary
```

#### Pre-training

- Foundation on 2T tokens of diverse text
- Instruction-tuning for better few-shot learning
- Already capable of basic sequence-to-sequence tasks

### 4. LoRA Adapter Layer

#### LoRA Principles

- **Low-Rank Decomposition**: A = BA^T (B∈ℝ^{d×r}, A∈ℝ^{r×k})
- **Rank**: r = 8 (default)
- **Alpha**: 16 (scaling factor)
- **Trainable Parameters**: ~600K per adapter (0.6% of base model)

#### Adapter Architecture

```
Original Weights (W): frozen
        ↓
LoRA Weight Update (ΔW = BA^T): trainable
        ↓
Effective Weights: W + ΔW
```

#### Applied Layers

- Query projections (Q)
- Value projections (V)
- Output projections (O)
- Feed-forward layers (up/down projections)

#### Specialized Adapters

1. **mech_uspto_adapter**
   - Training: Standard USPTO dataset
   - Focus: Mechanistic prediction
   - Best for: General mechanistic reactions

2. **mech_uspto_31k_adapter**
   - Training: Focused 31K mechanistic dataset
   - Focus: High-quality mechanistic data
   - Best for: Refined mechanistic predictions

3. **mech31k_aug_adapter**
   - Training: 31K + data augmentation
   - Focus: Improved generalization
   - Best for: Robustness to variations

4. **ord_adapter**
   - Training: Order of reactants (ORD) dataset
   - Focus: Reactant order prediction
   - Best for: Reaction sequence optimization

5. **uspto_llm_adapter**
   - Training: Full USPTO dataset
   - Focus: General USPTO reactions
   - Best for: Broad reaction coverage

### 5. Training Pipeline

#### Training Workflow

```
Data Loading
    ↓
Batch Creation (size: 8-16)
    ↓
Forward Pass
    ├── Tokenization
    ├── Encoder Processing
    ├── Decoder Processing
    └── Output Projection
    ↓
Loss Computation (CrossEntropyLoss)
    ↓
Backward Pass
    ├── Gradient Computation
    ├── LoRA-only updates
    └── Base model frozen
    ↓
Optimizer Step (AdamW)
    ├── Learning Rate: 2e-4
    ├── Weight Decay: 0.01
    └── Gradient Clipping: 1.0
    ↓
Checkpoint Saving
    └── Every N steps
```

#### Hyperparameters

| Parameter             | Value | Notes                      |
| --------------------- | ----- | -------------------------- |
| Learning Rate         | 2e-4  | Adjusted per dataset       |
| Batch Size            | 8-16  | GPU memory dependent       |
| Gradient Accumulation | 2     | Effective batch size 16-32 |
| Epochs                | 3-5   | Early stopping enabled     |
| Warmup Steps          | 500   | Linear warmup              |
| Max Grad Norm         | 1.0   | Gradient clipping          |
| Optimizer             | AdamW | Decoupled weight decay     |

#### Training Features

- **Mixed Precision**: fp16 for memory efficiency
- **Gradient Accumulation**: Larger effective batch sizes
- **Learning Rate Scheduler**: Cosine annealing
- **Early Stopping**: Monitor validation loss
- **Checkpoint Saving**: Best model selection

### 6. Inference Pipeline

#### Inference Modes

**Greedy Decoding**

- Select highest probability token at each step
- Fast, deterministic
- For accuracy-focused predictions

**Beam Search**

- Maintain multiple hypotheses
- Beam width: 5-10
- For balanced quality and speed

**Sampling with Temperature**

- Stochastic token selection
- Temperature: 0.7-1.0
- For diverse predictions

**Top-K / Top-P Filtering**

- Restrict to top-K candidates
- Cumulative probability threshold
- For controlled diversity

#### Inference Steps

```
Input Preparation
    ├── SMILES string
    └── Tokenization
    ↓
Load Adapter Model
    ├── Base FLAN-T5
    └── LoRA weights
    ↓
Inference Mode
    ├── Model.eval()
    ├── No gradients
    └── GPU memory optimal
    ↓
Generate Output
    ├── Decoding strategy
    ├── Max length: 256
    └── Early stopping on [EOS]
    ↓
Post-Processing
    ├── Tokenizer decode
    ├── RDKit validation
    └── Output formatting
```

### 7. Evaluation & Metrics

#### Automatic Metrics

- **BLEU Score**: N-gram overlap (0-1 scale)
- **ROUGE Score**: Recall-Oriented metric (0-1 scale)
- **Exact Match**: Perfect prediction rate (%)

#### Chemistry-Specific Metrics

- **SMILES Validity**: Valid RDKit SMILES (%)
- **Canonical Matching**: Canonical SMILES equivalence
- **Molecular Similarity**: Tanimoto similarity to reference

#### Custom Metrics

- **Reaction Success Rate**: Valid chemical reactions
- **Top-K Accuracy**: Target in top-K predictions
- **Mean Reciprocal Rank**: Position of correct answer

### 8. Output Layer

#### Output Directories

```
outputs/
├── results/
│   ├── predictions.csv          # Model predictions
│   ├── evaluation_metrics.json  # Quantitative metrics
│   └── error_analysis.json      # Error statistics
├── topk/
│   ├── top_1_results.csv        # Rank 1 predictions
│   ├── top_5_results.csv        # Top 5 candidates
│   └── top_10_results.csv       # Top 10 candidates
└── logs/
    └── inference_TIMESTAMP.log  # Execution logs
```

#### Result Format (CSV)

```
input_smiles,predicted_smiles,confidence,valid,similarity,rank
CCO,CC(C)O,0.95,True,0.87,1
CC(C)O,CCO,0.92,True,0.82,2
```

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│ INPUT: Raw Reactions (SMILES/CSV)                          │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ PREPROCESSING                                               │
│ - Tokenization (SentencePiece)                             │
│ - Validation (RDKit)                                        │
│ - Splitting (Train/Val/Test)                              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ BASE MODEL: FLAN-T5 Base                                    │
│ - Frozen weights                                            │
│ - 100M parameters                                           │
│ - Encoder-Decoder architecture                             │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ LoRA ADAPTERS                                               │
│ - Task-specific layers                                      │
│ - 0.6M trainable parameters                               │
│ - Frozen base model                                         │
└────────────────────┬────────────────────────────────────────┘
                     │
          ┌──────────┴──────────┬─────────────────┐
          │                     │                 │
          ▼                     ▼                 ▼
    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
    │ TRAINING     │    │ VALIDATION   │    │ INFERENCE    │
    │ - Loss calc  │    │ - Eval met.  │    │ - Decoding   │
    │ - Backprop   │    │ - Metric mon │    │ - Validation │
    │ - Optimizer  │    │ - Save best  │    │ - Formatting │
    └──────┬───────┘    └──────┬───────┘    └──────┬───────┘
           │                   │                   │
           └───────────────────┼───────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ OUTPUTS              │
                    │ - Results CSV        │
                    │ - Metrics JSON       │
                    │ - Logs               │
                    └──────────────────────┘
```

## Model Interaction Diagram

```
Input SMILES
    │
    ├─→ Tokenizer.encode()
    │        │
    │        └─→ Token IDs: [CLS] ... [SEP]
    │
    ├─→ FLAN-T5 Encoder
    │        │
    │        ├─→ Embedding Layer
    │        │        │
    │        │        └─→ 768-dim embeddings
    │        │
    │        ├─→ 12 Transformer Layers
    │        │        │
    │        │        ├─→ Multi-head Attention (8 heads)
    │        │        ├─→ Feed-Forward (2048 dim)
    │        │        └─→ Layer Norm
    │        │
    │        └─→ Encoder Output: [B, L, 768]
    │
    ├─→ LoRA Adapter (Encoder)
    │        │
    │        └─→ Apply ΔW = BA^T updates
    │                 │
    │                 └─→ Modified Encoder Output
    │
    ├─→ FLAN-T5 Decoder
    │        │
    │        ├─→ Previous token embeddings
    │        │
    │        ├─→ 12 Transformer Layers
    │        │        │
    │        │        ├─→ Self-Attention
    │        │        ├─→ Cross-Attention (to encoder)
    │        │        ├─→ Feed-Forward
    │        │        └─→ Layer Norm
    │        │
    │        └─→ Decoder Output: [B, L, 768]
    │
    ├─→ LoRA Adapter (Decoder)
    │        │
    │        └─→ Apply ΔW updates
    │
    ├─→ Output Projection
    │        │
    │        └─→ Logits: [B, L, Vocab_Size]
    │
    ├─→ Decoding Strategy
    │        │
    │        ├─→ Greedy / Beam / Sampling
    │        │
    │        └─→ Token IDs
    │
    ├─→ Tokenizer.decode()
    │        │
    │        └─→ Output SMILES
    │
    └─→ RDKit Validation
           │
           └─→ Valid/Invalid + Canonical SMILES
```

## Performance Considerations

### Memory Usage

- **Base Model**: ~400 MB (float32)
- **LoRA Adapters**: ~6 MB each
- **Batch Size 8**: ~8 GB GPU memory
- **Batch Size 16**: ~14 GB GPU memory

### Training Time (per adapter)

- **Dataset**: ~50K examples
- **Epochs**: 3
- **Batch Size**: 16
- **GPU**: V100
- **Time**: ~4-6 hours

### Inference Speed

- **Latency**: 50-200ms per sample (GPU)
- **Throughput**: 50-100 samples/sec (batch of 32)
- **Model Loading**: ~2 seconds

## Hardware Requirements

### Minimum

- GPU: 8 GB VRAM (single)
- CPU: 8 cores
- RAM: 32 GB
- Storage: 100 GB

### Recommended

- GPU: 32 GB VRAM (multiple)
- CPU: 32 cores
- RAM: 256 GB
- Storage: 500 GB

### High Performance (HPC)

- GPU: V100/A100 (8x)
- CPU: 256+ cores
- RAM: 2+ TB
- Storage: 10+ TB

## Extension Points

### Adding New Adapters

1. Prepare dataset in CSV format
2. Create training script
3. Configure hyperparameters
4. Train and validate
5. Store in `models/lora/` directory

### Adding New Datasets

1. Format as CSV with columns: input, output
2. Place in `datasets/raw/`
3. Update preprocessing scripts
4. Test with sample data

### Custom Metrics

1. Implement in evaluation module
2. Add to metrics computation
3. Update result output format
4. Document in results

## Monitoring & Logging

### Training Logs

- Loss curves
- Learning rate schedule
- Validation metrics
- Best model selection

### Inference Logs

- Processing time
- Prediction confidence
- RDKit validation results
- Error statistics

### System Logs

- GPU utilization
- Memory usage
- Disk I/O
- Network (if distributed)

---

**Document Version**: 1.0  
**Last Updated**: May 2024  
**Architecture**: Stable
