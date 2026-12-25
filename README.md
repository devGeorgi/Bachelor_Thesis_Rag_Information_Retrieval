# News RAG Experiments

A thesis project exploring retrieval-augmented generation (RAG) over a labelled
news dataset. The experiments compare text chunking and retrieval settings and
evaluate whether generated answers are supported by retrieved headlines.

## Project files

- `rag_pipeline_improved.py` — main configurable experiment and evaluation pipeline.
- `rag_pipeline.py` — earlier interactive prototype.
- `*.ipynb` — notebooks documenting the development and exploration.
- `labelled_newscatcher_dataset.csv` — input news dataset used by the pipeline.
- `evaluation_questions_*.csv` — question sets for evaluation runs.
- `run_*.ps1` — PowerShell scripts for repeatable experiment suites.
- `Πτυχιακή.pdf` and `Παρουσίαση_Πτυχιακής.pdf` — thesis and presentation.

## Setup (Windows)

Python 3.11 is recommended. From the project folder, create and activate a
virtual environment, then install the pinned dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run an evaluation

See all supported options:

```powershell
.\venv\Scripts\python.exe .\rag_pipeline_improved.py --help
```

Run the final question set against the first 1,000 dataset rows:

```powershell
.\venv\Scripts\python.exe .\rag_pipeline_improved.py `
  --sample-mode first `
  --max-source-docs 1000 `
  --questions-file .\evaluation_questions_final.csv
```

The supplied PowerShell suites can also be run directly, for example:

```powershell
.\run_final_evaluation.ps1
```

On the first run, the language and embedding models are downloaded
automatically. Model files are stored in `cache/`, the generated vector index
in `chroma_data/`, and run outputs in `experiment_logs/`. These are local,
re-creatable files and are intentionally excluded from Git.
