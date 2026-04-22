# Baseline Model Comparison

This project compares four classical NLP baseline models on the 20 Newsgroups dataset.

## Files

- `main.py` runs the baseline comparison
- `requirements.txt` lists the required Python packages
- `README.md` gives setup and run instructions

## Setup

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Run

Run the project with:

```bash
python main.py
```

## Expected Output

The script prints accuracy and macro F1 for each model, and shows the best model by accuracy and macro F1.

## One-line Reproducible Run

```bash
git clone https://github.com/MeganKaramagi/Baseline_Model_Comparison.git ; cd Baseline_Model_Comparison ; pip install -r requirements.txt ; python main.py
```

## Alternative (Virtual Environment)

```bash
git clone https://github.com/MeganKaramagi/Baseline_Model_Comparison.git
cd Baseline_Model_Comparison
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```