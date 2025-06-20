# Embedding
This repository handles the embedding of entries in the Reportorium Germanicum in json format.
It uses sentence_transformers, a python framework which provides pretrained embedding moduls

## Installation
1. Activate a virtual enviroment
```bash
    py -m venv venv
    venv/Scripts/activate
```
2. Installing numpy, scikit-learn and sentence_transformers and other requirements
```bash
    pip install -re requirements.txt
```

Alternatively, you can use the setup_env.bat if you are on Windows.

## Submodule
This repository uses the RG_data repository which transforms the raw data to json files
## Notes
This repository is still a work in progress.
