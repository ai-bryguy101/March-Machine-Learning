# 🏀 March Machine Learning Mania 2026

[![tests](https://github.com/ai-bryguy101/March-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/ai-bryguy101/March-Machine-Learning/actions/workflows/tests.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20%2B%20attention-EE4C2C)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Neural network approach to predicting NCAA March Madness tournament outcomes.

**Competition:** [Kaggle March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)  
**Prize Pool:** $50,000  
**Evaluation:** Log Loss (lower is better)

---

## 🎯 Our Approach: MarchNet

Instead of traditional ML (XGBoost, logistic regression), we built a custom neural network that:

1. **Learns sequential context** — Processes games chronologically through the season using a GRU, so the model understands a team's journey (early struggles, late-season run, etc.)

2. **Uses matchup-specific attention** — For Duke vs Kansas, the model attends over Duke's game history asking "which of Duke's games are most relevant for playing against Kansas?" (Maybe their game vs Baylor, a similar team)

3. **Aggressively calibrates** — March Madness is chaotic. We shrink all predictions toward 50% to avoid catastrophic log loss penalties from confident wrong predictions.

---

## 📁 Project Structure

```
March-Machine-Learning/
├── preprocessing.py        # Kaggle CSVs → per-team, per-season game sequences
├── team_encoder.py         # Component 1: game stats → 512-dim team embedding
├── game_processor.py       # Component 2: GRU that updates both teams after each game
├── attention_matchup.py    # Component 3: multi-head attention over a team's past games
├── prediction_head.py      # Component 4: matchup → win probability, with shrinkage
├── marchnet.py             # Full model: encoder + GRU + attention + prediction head
├── pretrain.py             # Phase 1: pre-train on every regular-season game
├── finetune.py             # Phase 2: fine-tune on past tournament games
├── calibrate.py            # Phase 3: fit how far to pull predictions toward 50%
├── generate_submission.py  # Write the Kaggle submission CSV
├── tests/                  # Smoke tests, run on every push
├── deep-research-report.md # Background research on the competition and methods
├── docs/
│   ├── ARCHITECTURE.md     # Neural network specification
│   ├── STRATEGY.md         # Competition strategy
│   ├── PROMPTS.md          # AI prompts used during development
│   └── PROJECT_LOG.md      # Session-by-session progress
├── Requirements.txt
└── LICENSE
```

Each model file runs a small self-check with `python <file>.py`.

---

## 🚀 Quick Start

```bash
git clone https://github.com/ai-bryguy101/March-Machine-Learning.git
cd March-Machine-Learning
python -m venv venv && source venv/bin/activate
pip install -r Requirements.txt torch

# Kaggle data (pip install kaggle) into data/raw/
kaggle competitions download -c march-machine-learning-mania-2026
unzip march-machine-learning-mania-2026.zip -d data/raw/

python preprocessing.py data/raw     # build season sequences
python pretrain.py --help            # phase 1: pre-training options
python finetune.py --help            # phase 2: fine-tune on tournament games
python calibrate.py --help           # phase 3: calibration
python generate_submission.py --help # write the submission file

pip install pytest && python -m pytest -q   # smoke tests
```

---

## 🧠 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         MarchNet                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Team A's Season                    Team B's Season              │
│  ┌─────────────┐                    ┌─────────────┐              │
│  │ Game Stats  │ ×30                │ Game Stats  │ ×30          │
│  └──────┬──────┘                    └──────┬──────┘              │
│         ▼                                  ▼                     │
│  ┌─────────────┐                    ┌─────────────┐              │
│  │Team Encoder │ (shared weights)   │Team Encoder │              │
│  └──────┬──────┘                    └──────┬──────┘              │
│         ▼                                  ▼                     │
│  ┌─────────────┐                    ┌─────────────┐              │
│  │     GRU     │ Sequential         │     GRU     │              │
│  │  Processor  │ Processing         │  Processor  │              │
│  └──────┬──────┘                    └──────┬──────┘              │
│         │                                  │                     │
│         ▼                                  ▼                     │
│     [Embedding]◄───────────────────►[Embedding]                  │
│     + History      Attention         + History                   │
│         │              │                  │                      │
│         └──────────────┼──────────────────┘                      │
│                        ▼                                         │
│              ┌─────────────────┐                                 │
│              │ Prediction Head │                                 │
│              │   + Shrinkage   │                                 │
│              └────────┬────────┘                                 │
│                       ▼                                          │
│                 P(A wins) ∈ [0.35, 0.65]                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Embedding dim | 512 | High-dimensional for nuance |
| GRU layers | 1 | Simple, avoid overfitting |
| Attention heads | 8 | Standard transformer default |
| Dropout | 0.3 | Moderate regularization |
| Shrinkage | 0.5 | Aggressive pull toward 50% |

---

## 📈 Progress

See `docs/PROJECT_LOG.md` for detailed session-by-session notes.

**Current Status:**
- ✅ Architecture designed
- ✅ Core components implemented (Encoder, GRU, Attention, Head)
- ✅ Preprocessing pipeline
- ✅ Phase 1 pre-training script
- ✅ Fine-tuning, calibration and submission scripts
- 🔲 Full training run and a scored Kaggle submission
- 🔲 Validation on Stage 1
- 🔲 Generate Stage 2 submission

---

## 🛠 Tools Used

- **PyTorch** — Neural network framework
- **Claude AI** — Architecture design, code generation, debugging
- **Pandas/NumPy** — Data processing

This project uses AI assistance for development. All tools meet the competition's Reasonableness Standard.

---

## 📄 License

Competition data is CC-BY 4.0. Code is MIT licensed (see `LICENSE`).
