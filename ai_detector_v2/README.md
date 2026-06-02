# AI Detector Pro v2 — Production Project

## Project Structure

```
ai_detector_v2/
├── data/
│   ├── raw/                  ← Downloaded raw datasets
│   ├── processed/            ← Intermediate processing
│   └── Final_Dataset/        ← Ready-to-train split
│       ├── train/{REAL,FAKE}
│       ├── val/{REAL,FAKE}
│       └── test/{REAL,FAKE}
├── src/
│   ├── data/
│   │   └── download_phase1.py   ← Phase 1: 140k dataset
│   ├── models/
│   │   ├── architecture.py      ← EfficientNet-B3 / ConvNeXt
│   │   └── train.py             ← Full training pipeline
│   └── evaluation/
│       └── evaluate.py          ← Metrics + confusion matrix
├── api/
│   ├── main.py               ← FastAPI server
│   └── model_cache.py        ← Shared inference engine
├── app/
│   └── streamlit_app.py      ← Web UI
├── models/checkpoints/       ← Saved .pth files
└── requirements.txt
```

## Quickstart

### 1. Install dependencies
```bash
conda activate detector_pro
pip install -r requirements.txt
```

### 2. Setup Kaggle API (one time)
- Go to kaggle.com/settings → Create New Token → download kaggle.json
```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Download Phase 1 Dataset
```bash
cd ai_detector_v2
python src/data/download_phase1.py
```

### 4. Train Model
```bash
python src/models/train.py
```

### 5. Evaluate
```bash
python src/evaluation/evaluate.py
```

### 6. Run FastAPI
```bash
uvicorn api.main:app --reload --port 8000
# Docs at: http://localhost:8000/docs
```

### 7. Run Streamlit UI
```bash
streamlit run app/streamlit_app.py
```
