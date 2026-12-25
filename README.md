# News RAG Research

This repository accompanies an undergraduate thesis on retrieval-augmented
generation (RAG) using a labelled news-headline dataset. The main pipeline
retrieves relevant headlines and evaluates whether generated answers are
grounded in that context.

## Contents

- `rag_pipeline_improved.py` — primary experiment and evaluation pipeline.
- `rag_pipeline.py` — earlier interactive prototype.
- `llms-embeddings-vector-databases-search.ipynb` — notebook exploring
  embeddings, FAISS, Chroma, and question answering.
- `labelled_newscatcher_dataset.csv` — source headline dataset.
- `evaluation_questions_*.csv` — pilot, final, and grounding-regression
  question sets.
- `run_*.ps1` — PowerShell experiment and evaluation runners.
- `Πτυχιακή.pdf` and `Παρουσίαση_Πτυχιακής.pdf` — thesis and presentation.

## Setup

The supplied runner scripts use Windows PowerShell. Python 3.11 is recommended.
From the project directory:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt
$env:PYTHONIOENCODING = "utf-8"
```

## Run the final evaluation

This runner uses the final question set and the experiment settings defined in
`run_final_evaluation.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_final_evaluation.ps1
```

To inspect the pipeline's other options:

```powershell
.\venv\Scripts\python.exe .\rag_pipeline_improved.py --help
```

## Generated files

The first run downloads the language and embedding models and may require
substantial disk space. Model files, the generated Chroma index, and experiment
logs are stored in `cache/`, `chroma_data/`, and `experiment_logs/`. These
re-creatable outputs are excluded from Git.
