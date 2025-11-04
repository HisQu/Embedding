'''
This module provides quality of life features for embedding regest
volumes. It is to use embed_rg() for embeding regests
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
import pandas as pd
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RG_EMBEDDED_DIR = PROJECT_ROOT / "RG_embedded"
RG_JSON_DIR = PROJECT_ROOT / "RG_data" / "rg_json"
SCRIPTS_DIR = PROJECT_ROOT / "RG_data" / "scripts"

DATA_DIR = PROJECT_ROOT / "data"
DATA_RG_JSON_DIR = DATA_DIR / "rg_json"
DATA_META_DIR = DATA_DIR / "meta"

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

def abk_korrigieren(abk_list: list[tuple[str, str]]) -> list[tuple[str, str]]:
    '''
    Korrigiert Abkürzungsauflösungen
    '''
    new_abk_list = []
    for abk in abk_list:
        if '?' in abk[1]:
            if abk[1] != '?':
                new_abk_list += [(abk[0], "".join(abk[1].split('?')))]
        else:
            new_abk_list += [abk]
    return new_abk_list

def abk_finden():
    '''
    Erstellt eine json Datei, mit eindeutigen Abkürzungen die in den
    Regesten verwendet werden
    
    Verwendete Dateien:
    ./data/meta/RGAbkVerz.xls
    ./data/meta/Dioc-Abkuerzungen.txt
    
    Die Abkürzungen werden in absteigender Länge sortiert, damit lange
    Abkürzungen wie zum Beispiel 'o. fr. herem. s. Aug.' aufgelöst
    werden, bevor einzelne enthaltene Wörter auf gelöst werden und die
    Abkürzung nicht mehr erkannt wird
    
    Schema der erstellten json Datei ./data/meta/eindeutigeAbk.json:
    {int: {'Abkuerzung': str, 'Ausformulierung': str}}
    '''
    # Use the moved data directory
    meta_dir = DATA_META_DIR
    
    data = pd.read_excel(meta_dir / "RGAbkVerz.xls", engine="xlrd")
    letzter_index = data.dropna(how="all").index[-1]

    # Einträge der ersten Spalte sind genau dann Einträge, wenn in der
    # zweiten Spalte ein Eintrag steht und die erste Spalte der
    # nächsten Zeile nicht leer ist 
    abk_list = []
    for i in range(0, letzter_index - 1):
        if not pd.isna(data.iloc[i, 0]) and not pd.isna(data.iloc[i + 1, 0]) and not pd.isna(data.iloc[i, 1]):
            abk_list += [(data.iloc[i, 0], data.iloc[i, 1])]

    # Fängt die letzte Abkürzung ein
    if not pd.isna(data.iloc[letzter_index, 0]) and not pd.isna(data.iloc[letzter_index, 1]):
        abk_list += [(data.iloc[letzter_index, 0], data.iloc[letzter_index, 1])]

    i = 0
    with open(meta_dir / 'Dioc-Abkuerzungen.txt', 'r', encoding="utf-8") as txt_file:
        # Turns lines into abbreviation -solution pairs
        # Example: August.=Augustensis@Augsburg -> (August, Augustensis)
        for line in txt_file:
            if i % 2 == 0:
                line = line.split('.')
                abk_list += [(line[0], line[1][1:].split('@')[0])]
            i += 1

    i = 0

    # Sorts abk_list by length
    abk_list.sort(key=lambda s: len(s[0]))
    abk_list.reverse()
    abk_list = abk_korrigieren(abk_list)

    n = 0
    abk_format = {}
    # Creates a dictionary from the abk_list
    for abk in abk_list:
        abk_format[n] = {'Abkuerzung': abk[0], 'Ausformulierung': abk[1]}
        n += 1

    with open(meta_dir / 'eindeutigeAbk.json', "w", encoding="utf-8") as json_file:
        json.dump(abk_format, json_file, ensure_ascii=False, indent=4)

def punkte_einfuegen(unresolved_text: str, resolved_text: str) -> str:
    '''
    Fügt die Punkte die für die regulären Ausdrücke entfernt wurden wieder ein.
    '''
    resolved_text.strip()
    word_list = []
    for word in unresolved_text.replace(',', '').split(' '):
        if word[-1:] == '.' and word != '.' and word not in word_list and re.search(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text):
            split = re.split(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text)
            text = ''
            for n in range(0, len(split) - 1):
                text = text + split[n] + word
            resolved_text = text + split[len(split) - 1]
            word_list += [word]
    return resolved_text

def abk_ersetzen(input_path: Path, output_path: Path):
    '''
    Formuliert eindeutige Abkürzungen in der eingegebenen Regeste aus.
    Hierfür wird ./data/meta/eindeutigeAbk.json verwendet
    '''
    # Use the moved data directory
    meta_dir = DATA_META_DIR
    
    with open(meta_dir / 'eindeutigeAbk.json', "r", encoding="utf-8") as abk_json:
        abk_data = json.load(abk_json)

    with open(input_path, 'r', encoding="utf-8") as rg:
        rg_data = json.load(rg)

    rg_keys = list(rg_data.keys())

    for key in rg_keys:
        rg_data[key]['header']['resolved_text'] = rg_data[key]['header']['text'].replace(".", "")

        if 'subentries' in rg_data[key]:
            key_subentries = list(rg_data[key]['subentries'])
        else: key_subentries = []

        for subentry in key_subentries:
            rg_data[key]['subentries'][subentry]['resolved_text'] = rg_data[key]['subentries'][subentry]['text'].replace(".", "")

        for abk in abk_data:
            abk_kurz = r'\b' + abk_data[abk]['Abkuerzung'] + r'\b'
            abk_lang = abk_data[abk]['Ausformulierung']

            rg_data[key]['header']['resolved_text'] = re.sub(
                abk_kurz.replace(".", ""),
                abk_lang,
                rg_data[key]['header']['resolved_text'],
                flags=re.IGNORECASE)

            for subentry in key_subentries:
                rg_data[key]['subentries'][subentry]['resolved_text'] = re.sub(
                    abk_kurz.replace(".", ""),
                    abk_lang,
                    rg_data[key]['subentries'][subentry]['resolved_text'],
                    flags=re.IGNORECASE)

        rg_data[key]['header']['resolved_text'] = punkte_einfuegen(
            rg_data[key]['header']['text'], rg_data[key]['header']['resolved_text'])

        for subentry in key_subentries:
            rg_data[key]['subentries'][subentry]['resolved_text'] = punkte_einfuegen(
                rg_data[key]['subentries'][subentry]['text'],
                rg_data[key]['subentries'][subentry]['resolved_text'])

    with open(output_path, "w", encoding="utf-8") as rg_ausform:
        json.dump(rg_data, rg_ausform, ensure_ascii=False, indent=4)

def resolve_abbreviations_for_all_rg():
    '''
    Ersetzt die Abkürzungen in allen Regesten
    '''
    # Use the moved data directory
    rg_json_dir = DATA_RG_JSON_DIR
    
    # First ensure abbreviations dictionary exists
    meta_dir = DATA_META_DIR
    abk_file = meta_dir / 'eindeutigeAbk.json'
    
    if not abk_file.exists():
        print("--> Creating abbreviations dictionary...")
        abk_finden()
    
    for i in range(1, 11):
        input_path = rg_json_dir / f'rg{i}.json'
        output_path = rg_json_dir / f'rg{i}.json'
        if input_path.exists():
            abk_ersetzen(input_path, output_path)
            print(f"✅ Resolved abbreviations in rg{i}")

def embed_regest(rg_list: list[int]|None, model: SentenceTransformer,
             model_name: str, resolved: bool = True):
    '''
    Embeds the regest volumes spezified in rg_list with the given
    embedding model and stores the result in a FAISS vector store in
    './RG_embedded'.

    If a volume is already embedded, it wont be embedded again.
    
    Args:
        space (list[int]):
            List of IDs to embed. If None, all records are embedded.
            Example: space = [3] will embed record set rg3.
        model (SentenceTransformer):
            Used to embed the individual entries.
        model_name (str):
            The name of the embedding model to use.
        resolved (bool, optional):
            If True, uses the version of the regests with expanded
            abbreviations.
    
    Returns:
        None
    Creates a document in './RG_embedded', that contains the embedded
    individual entries. If this document exists already the method
    embeds and then adds volumes that have not been in the vectorstore
    so far. All vectors are L2-normalized to length 1
    '''
    RG_EMBEDDED_DIR.mkdir(exist_ok=True)

    if resolved is True:
        res = 'resolved'
    else: res = 'unresolved'

    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'

    if index_path.exists():
        index = faiss.read_index(str(index_path))
    else:
        d = len(model.encode('Ich bin ein Test'))
        index = faiss.IndexFlatIP(d)
        index = faiss.IndexIDMap(index)

    # all_ids contains all vector manually given ids in the index
    all_ids = faiss.vector_to_array(index.id_map)

    if rg_list is None:
        rg_list = [i for i in range(1, 11)]

    rg_json_dir = DATA_RG_JSON_DIR

    if resolved is True:
        needs_resolving = True

        first_file_path = rg_json_dir / f"rg{rg_list[0]}.json"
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
            resolve_abbreviations_for_all_rg()

        text = 'resolved_text'
    else:
        text = 'text'

    total_rg_files = len(rg_list)
    print(f"Starting embedding for {total_rg_files} files.")

    for i, n in enumerate(rg_list):
        json_file_path = rg_json_dir / f'rg{n}.json'
        with open(json_file_path, 'r', encoding='utf-8') as json_file:
            rg_data = json.load(json_file)

        # Ignore faulty rg_ids
        rg_keys = [key for key in rg_data.keys() if "_AM_" not in key]
        if int(str(rg_keys[0]) + '001') not in all_ids:
            total_keys_in_file = len(rg_keys)
            for j, key in enumerate(rg_keys):
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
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
    
    embed_regest([3], SentenceTransformer('all-mpnet-base-v2'), 'all-mpnet', True)

    # RG_LIST = [3]
    # for model_info in models_to_process:
    #     print(f"\n--- Verarbeite Modell: {model_info['name']} ---")
    #     try:
    #         start = time.time()
    #         model = SentenceTransformer(model_info['id'])
    #         embed_regest(
    #             rg_list=RG_LIST,
    #             model=model, 
    #             model_name=model_info['name'], 
    #             resolved=True
    #         )
    #         end = time.time()
    #         duration = end - start
    #         print(f"Embedded RG Volumes in {duration:2f} seconds.")
    #     except Exception as e:
    #         print(f"!! Fehler bei der Verarbeitung von Modell {model_info['id']}: {e}")