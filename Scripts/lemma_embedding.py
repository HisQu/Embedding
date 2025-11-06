'''
This module provides a method for embedding volumes of the Repertorium
Germanicum. 
'''
import json
import sys
import os
from pathlib import Path
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import faiss


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RG_EMBEDDED_DIR = PROJECT_ROOT / "RG_embedded"
RG_JSON_DIR = PROJECT_ROOT / "RG_data" / "rg_json"
SCRIPTS_DIR = PROJECT_ROOT / "RG_data" / "scripts"

def padding(i: int, digit: int) -> str:
    '''
    Converts int i in a str with length digit
    '''
    n = 10
    while digit > 0:
        digit -= 1
        if i < n:
            return str('0' * digit + str(i))
        n *= 10
    return str(i)

def lemma_embedding(rg_list: list[int]|None, model: SentenceTransformer,
             model_name: str, resolved: bool = True):
    '''
    Embeds the regest volumes spezified in the rg_list with the given
    embedding model and stores the result in a FAISS vector store in
    './RG_embedded'.

    If a volume is already embedded, it won't be embedded again.
    
    Args:
        rg_list (list[int]):
            List of IDs to embed. If None, all records are embedded.
            Example: space = [3] will embed record set rg3.
        model (SentenceTransformer):
            Used to embed the individual entries.
        model_name (str):
            (Shortened) name of the embedding model. Will be used to
            name the corresponding vectorstore
        resolved (bool, optional):
            If True, uses the version of the regests with expanded
            abbreviations.
    
    Returns:
        None
    Creates a document in './RG_embedded', that contains the embedded
    individual entries. If this document exists already the method
    embeds and then adds volumes that have not been in the vectorstore
    so far. All vectors are L2-normalized to length 1.
    '''
    RG_EMBEDDED_DIR.mkdir(exist_ok=True)

    if resolved is True:
        res = 'resolved'
    else: res = 'unresolved'

    # Vector store name: <model_name>_<res>
    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'

    if index_path.exists():
        index = faiss.read_index(str(index_path))
    else:
        d = len(model.encode('Ich bin ein Test'))
        index = faiss.IndexFlatIP(d)
        index = faiss.IndexIDMap(index)

    # all_ids contains all manually given vector ids in the index
    all_ids = faiss.vector_to_array(index.id_map)

    if rg_list is None:
        rg_list = [i for i in range(1, 11)]

    if resolved is True:
        needs_resolving = True

        first_file_path = RG_JSON_DIR / f"rg{rg_list[0]}.json"
        with open(first_file_path, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)

        first_entry_key = list(sample_data.keys())[0]

        # Checks whether the abbreviations in the rg volume have been resolved
        if 'resolved_text' in sample_data[first_entry_key]['header']:
            needs_resolving = False
        else:
            print("--> 'resolved_text' key not found. Running abbreviation resolving script.")

        # Runs resolving_abbreviations script in RG_Data submodule in case the
        # abbreviations have not been resolved
        if needs_resolving:
            script_to_run = SCRIPTS_DIR / "resolving_abbreviations_json.py"
            print(f"--> Executing: python {script_to_run}")
            os.system(f'python "{script_to_run}"')

        text = 'resolved_text'
    else:
        text = 'text'

    total_rg_files = len(rg_list)
    print(f"Starting embedding for {total_rg_files} files.")

    for i, n in enumerate(rg_list):
        json_file_path = RG_JSON_DIR / f'rg{n}.json'
        with open(json_file_path, 'r', encoding='utf-8') as json_file:
            rg_data = json.load(json_file)

        # Ignore faulty rg_ids
        rg_keys = [key for key in rg_data.keys() if "_AM_" not in key]
        if int(str(rg_keys[0]) + '001') not in all_ids:
            total_keys_in_file = len(rg_keys)
            for j, key in enumerate(rg_keys):
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
                    # Embeds <header_text>+<subentry_text> for all subentries
                    for k, subentry in enumerate(key_subentries):
                        full_text = rg_data[key]['header'][text] + rg_data[key]["subentries"][subentry][text]
                        vector = model.encode(str(full_text))
                        vector = normalize(
                            np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                        ids = np.array([int(key + padding(k + 1, 3))], dtype=np.int64)
                        index.add_with_ids(vector, ids)                
                else:
                    key_subentries = []

                progress = (j + 1) / total_keys_in_file
                bar_length = 50
                filled_length = int(bar_length * progress)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)

                # Updated text shows file progress AND key progress
                progress_text = f'File {i + 1}/{total_rg_files} (rg{n}.json): |{bar}| {progress:.1%} ({j + 1}/{total_keys_in_file} keys)'
                print(progress_text, end='\r')
                sys.stdout.flush()

            faiss.write_index(index, str(index_path))
            print()

        else:
            print(f"File {i + 1}/{total_rg_files} (rg{n}.json): Already embedded. Skipping.")

# sample usage
# embed_regest([3], SentenceTransformer('all-mpnet-base-v2'), 'all-mpnet', True)

if __name__ == "__main__":
    # Definition der Modelle, für die Embeddings erstellt werden sollen
    models_to_process = [
        {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
        {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name': 'paraphrase-multilingual'},
        {'id': 'sentence-transformers/LaBSE', 'name': 'LaBSE'},
        {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name': 'paraphrase-multilingual-mpnet'},
        {'id': 'intfloat/multilingual-e5-large', 'name': 'multilingual-e5-large'},
        {'id': 'silencesys/paraphrase-xlm-r-multilingual-v1-fine-tuned-for-latin', 'name': 'paraphrase-multilingual-for-latin'},
        {'id': 'thenlper/gte-large', 'name': 'gte-large'}
    ]
    # # Überprüfen und Erstellen aller Indizes
    print("===== ERSTELLE EMBEDDING-INDIZES =====")
    RG_LIST = [3]
    for model_info in models_to_process:
        print(f"\n--- Verarbeite Modell: {model_info['name']} ---")
        try:
            start = time.time()
            model = SentenceTransformer(model_info['id'])
            lemma_embedding(
                rg_list=RG_LIST,
                model=model, 
                model_name=model_info['name'], 
                resolved=True
            )
            end = time.time()
            duration = end - start
            print(f"Embedded RG Volumes in {duration:2f} seconds.")
        except Exception as e:
            print(f"!! Fehler bei der Verarbeitung von Modell {model_info['id']}: {e}")