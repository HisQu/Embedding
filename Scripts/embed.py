'''
Dieses Modul stellt Embedding Operationen zur Verfügung 
'''

import json
from typing import Union
import sys
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import numpy as np
import faiss
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RG_EMBEDDED_DIR = PROJECT_ROOT / "RG_embedded"
RG_JSON_DIR = PROJECT_ROOT / "RG_data" / "rg_json"
SCRIPTS_DIR = PROJECT_ROOT / "RG_data" / "scripts"

def padding(i: int) -> str:
    '''
    Macht aus einem ein- oder zweistelligen int einen zweistelligen
    str
    Bsp: padding(1) -> '01'
    '''
    if i < 10: 
        return str('00' + str(i))
    if i < 100:
        return str('0' + str(i))
    return str(i)

def get_rg_list(input: list[str]) -> list[int]:
    '''
    Nimmt eine Liste von Indize (str) und gibt die Liste der Regesten
    in denen die Einträge stehen zurück (int)
    '''
    rg_list = []
    for i in input:
        if i[1:3] not in rg_list:
            rg_list.append(int(i[1:3]))
    return rg_list

def embed_regest(rg_list: list[int], model: SentenceTransformer,
             model_name: str, resolved: bool = False):
    '''
    Embedded die Regesten mit den Nummern in space mithilfe des
    eingegebenen Models. Das Ergebnis wird als faiss vector store
    in './RG_embedded' gespeichert. 
    
    Falls die Regesten bereits eingebettet wurden, wird das Embedding
    nicht erneut berechnet.
    
    ### Parameter
    - space:    list[int]
                Liste der Nummern der einzubetenden Regesten. Umfasst, 
                wenn nicht anders angegeben alle Regesten
                Bsp: space = [3] -> rg3 wird embedded
    - model:    str
                Das zu verwendendee Embedding Model.
    - resolved: bool
                Falls True, wird die Version der Regesten mit
                aufgelösten Abkürzungen verwendet
    
    ### Rückgabe
    Es gibt keine Rückgabe aus der Funktion, aber es wird für jede
    Regeste ein Dokument in './RG_embedded' erstellt, dass die
    einzelnen Einträge embedded enthält.
    Die Vektoren sind auf Länge 1 normalisiert
    
    ### Hinweis
    Die von embed_rg() erstellten Dateien sollen nicht mit gepushed
    werden.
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

    all_ids = faiss.vector_to_array(index.id_map)

    if resolved is True:
        needs_resolving = True

        # Check the first file in the list to see if resolving is already done
        first_file_path = RG_JSON_DIR / f"rg{rg_list[0]}.json"
        with open(first_file_path, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)

        first_entry_key = list(sample_data.keys())[0]

        # Check if the 'resolved_text' key exists in the header
        if 'resolved_text' in sample_data[first_entry_key]['header']:
            needs_resolving = False
        else:
            print("--> 'resolved_text' key not found. Running abbreviation resolving script.")

        if needs_resolving:
            script_to_run = SCRIPTS_DIR / "resolving_abbreviations_json.py"
            print(f"--> Executing: python {script_to_run}")
            os.system(f'python "{script_to_run}"')

        text = 'resolved_text'
    else: 
        text = 'text'

    # Setup for chunking and progress bar
    total_rg_files = len(rg_list)
    print(f"Starting embedding for {total_rg_files} files.")

    for i, n in enumerate(rg_list):
        json_file_path = RG_JSON_DIR / f'rg{n}.json'
        with open(json_file_path, 'r', encoding='utf-8') as json_file:
            rg_data = json.load(json_file)

        rg_keys = [key for key in rg_data.keys() if "_AM_" not in key]
        if int(str(rg_keys[0]) + '000') not in all_ids:
            total_keys_in_file = len(rg_keys)
            for j, key in enumerate(rg_keys):
                vector = model.encode(rg_data[key]['header'][text])
                vector = normalize(
                    np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                index.add_with_ids(vector, int(key + '000'))
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
                else: key_subentries = []
                for k, subentry in enumerate(key_subentries):
                    vector = model.encode(str(rg_data[key]['header'][text] + rg_data[key]["subentries"][subentry][text]))

                    vector = normalize(
                        np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                    index.add_with_ids(vector, int(key + padding(k)))

                progress = (j + 1) / total_keys_in_file
                bar_length = 50
                filled_length = int(bar_length * progress)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)

                # Updated text shows file progress AND key progress
                progress_text = f'File {i + 1}/{total_rg_files} (rg{n}.json): |{bar}| {progress:.1%} ({j + 1}/{total_keys_in_file} keys)'
                print(progress_text, end='\r')
                sys.stdout.flush()
            print(type(index))
            print(index.index.__class__.__name__)
            print(index.__class__.__name__)

            faiss.write_index(index, f'./RG_embedded/{model_name}_{res}')
            print()

        else:
            print(f"File {i + 1}/{total_rg_files} (rg{n}.json): Already embedded. Skipping.")

    
def embed_entries(input: list[str], model: SentenceTransformer, model_name: str, resolved: bool = True) -> faiss.IndexIDMap:
    '''
    Embedded die eingegebenen Sätze mithilfe des gegebenen Models
    -> Soll zukünftig Faiss Vector Store zurückgeben
    
    ### Parameter
    - input:    list[str]
                Liste der einzubetenden Beispiele
    - model:    str
                Das zu verwendende Embedding Modell
    
    ### Rückgabe
    list[RegestObject]
    '''

    if resolved is True:
        res = 'resolved'
    else: 
        res = 'unresolved'

    try:
        int(input[0])
        # rg_list = get_rg_list(input)
        # embed_regest(rg_list, model, model_name, resolved)
        # index = get_vectors_search_space(input, faiss.read_index(f'./RG_embedded/{model_name}_{res}'))

    except ValueError:
        d = len(model.encode('Ich bin ein Test'))
        index = faiss.IndexIDMap(faiss.IndexFlatIP(d))
        for i, sentence in enumerate(input):
            vector = model.encode(sentence)
            vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
            index.add_with_ids(vector, i)

    return index

def get_vectors_search_space(space: list[str], index: faiss.IDSelectorArray):
    '''
    Nimmt eine Liste von Indize und einen Faiss Vector Store und
    gibt einen Vector Store in dem nur die in space enthaltenen Indize
    und zugehörigen Vektoren enthalten sind
    '''
    
    # new_index = faiss.IndexIDMap(index.d)
    
    
    # # new_index = faiss.IndexIDMap(faiss.IndexFlatIP(index.d))

    # all_ids = faiss.vector_to_array(index.id_map).reshape(-1)
    # id_pos = {id_: i for i, id_ in enumerate(all_ids)}
    

    # for i in all_ids:
    #     for j in space:
    #         if str(i)[:-3] == j:
    #             pos = id_to_pos.get(j)
    # #         if str(i)[:-3] == j:
    # #             vector = index.reconstruct(id_pos[i])
    # #             new_index.add_with_ids(vector, i)

    # return new_index

def retrieve_top_examples_list(
    input: list[str],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    resolved: bool,
    space: list[int],
    search_type: str = "all"
):
    '''
    Wrapper-Funktion, die eine Liste von Inputs (IDs oder Sätze) verarbeitet,
    indem sie für jeden Input `retrieve_top_examples` aufruft.
    '''
    top_examples = []
    for i in input:
        top_examples.append(retrieve_top_examples(
            i, model, model_name, n, space, resolved, search_type))
    return top_examples


def finde_sublemma_ids(lemma_id: str, all_index_ids: list[int]) -> list[int]:
    """
    Findet alle zugehörigen Sublemma-IDs für eine gegebene Lemma-ID.
    Beispiel: Für '10800004' findet es [10800004001, 10800004002].
    """
    return [
        stored_id for stored_id in all_index_ids
        if str(stored_id).startswith(lemma_id)
    ]


def retrieve_top_examples(
    input_id: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str],
    resolved: bool = True,
    search_type: str = "all"
) -> int:
    '''
    Bestimmt für einen einzelnen Input (ID oder Satz) die n ähnlichsten 
    Einträge aus dem definierten Suchraum (`space`).
    
    Die Ähnlichkeiten der Treffer werden mithilfe cosine_similarity
    bestimmt und als Zahl zwischen 0 und 1 dargestellt.
    Je höher die Zahl, desto höher die Ähnlichkeit.
    
    ### Parameter
    - input_id:     str
                    Ein einzelner String, der eine ID eines Regests (z.B. "10100001") ist.
                    TODO: Erweitern auf Sätze
    - model:        SentenceTransformer
                    Das zu verwendende Embeddingmodell
    - model_name:   str
                    Das zu verwendende Embedding Model.
    - n:            int
                    Anzahl der angezeigten Treffer
    - resolved:     bool
                    Falls True, wird die Version der Regesten mit
                    aufgelösten Abkürzungen verwendet
    - space:        list[str]
                    Liste der Nummern der Regesten die durchsucht werden
                    sollen. Umfasst, wenn nicht anders angegeben, alle
                    Regesten.
    - search_type   str
        - 'all': Es werden zusammengesetzte Header + Lemmas durchsucht (aktuell standard)
        - 'header': Es wird nur nach ähnlichen Headern gesucht (Noch nicht verfügbar)
        - 'lemma: Suche nach ähnlichen Lemmas (Noch nicht verfügbar)
                    

    ### Rückgabe
    - list
        Eine Liste von Tupeln `(ID, Ähnlichkeit)` für die Top-n-Treffer.
    '''
    res = 'resolved' if resolved else 'unresolved'
    path_str = f'{model_name}_{res}'
    index_path = RG_EMBEDDED_DIR / path_str

    # Index laden oder erstellen
    if not index_path.exists():
        rg_list = get_rg_list(space)
        embed_regest(rg_list, model, model_name, resolved)
    index = faiss.read_index(str(index_path))

    # Finde die Sublemmas unseres Abfrageregests und deren Positionen im Vector Store raus
    # und hole die Vektoren für diese Sublemmata
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}
    query_sublemma_ids = finde_sublemma_ids(input_id, all_ids_list)
    
    positions = [id_to_pos[sid] for sid in query_sublemma_ids if sid in id_to_pos]
    query_vectors = np.array([index.reconstruct(pos) for pos in positions])

    # Definiere den Suchraum mit einem Selektor
    space_prefixes = set(space)
    subset_ids = [sid for sid in all_ids_list if str(sid)[:-3] in space_prefixes]
    selector = faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))
    # Kleiner Puffer, weil wir evtl Lemmas doppelt finden, daher 5n
    distances, ids = index.search(query_vectors, k=n*5, params={'sel': selector}) 

    # Kombiniere, filtere und sortiere die Ergebnisse
    kombinierte_ergebnisse = {}
    query_ids_set = set(query_sublemma_ids)

    for i in range(len(ids)):
        for j, neighbor_id in enumerate(ids[i]):
            if neighbor_id != -1 and neighbor_id not in query_ids_set:
                score = distances[i][j]
                kombinierte_ergebnisse[neighbor_id] = max(kombinierte_ergebnisse.get(neighbor_id, 0), score)
    
    found_sublemmas = sorted(kombinierte_ergebnisse.items(), key=lambda item: item[1], reverse=True)
    
    # Jetzt auf die eigentlichen Lemmas zurückführen und auf n begrenzen
    # finale_lemma_treffer wird eine Liste von Tupeln (ID, Score)
    finale_lemma_treffer = []
    gesehene_lemmas = set()

    for sublemma_id, score in found_sublemmas:
        lemma_id_str = str(sublemma_id)[:-3]
        
        if lemma_id_str not in gesehene_lemmas:
            finale_lemma_treffer.append((int(lemma_id_str), score))
            gesehene_lemmas.add(lemma_id_str)
        
        if len(finale_lemma_treffer) == n:
            break
            
    return finale_lemma_treffer


# sample usage
# embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')

if __name__ == "__main__":
    mpnet_model = SentenceTransformer("all-mpnet-base-v2")
    multilingual_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # Erstelle die Indexe, falls sie nicht existieren
    print("Überprüfe/Erstelle Index für all-mpnet-base-v2...")
    embed_regest(range(1,11), mpnet_model, 'all-mpnet', True)
    
    print("\nÜberprüfe/Erstelle Index für paraphrase-multilingual-MiniLM-L12-v2...")
    embed_regest(range(1,11), multilingual_model, 'paraphrase-multilingual', True)

    # Definiere den Suchraum für die Beispiele
    example_space = [str(i) for i in range(10100001, 10302298)]

    print("\n--- Suche Top 10 für ID '10100001' mit mpnet ---")
    results1 = retrieve_top_examples(
        '10100001', 
        mpnet_model, 
        'all-mpnet', 
        10, 
        example_space, 
        True
    )
    print(results1)

    print("\n--- Suche Top 10 für ID '10100001' mit multilingual ---")
    results2 = retrieve_top_examples(
        '10100001', 
        multilingual_model, 
        'paraphrase-multilingual', 
        10, 
        example_space, 
        True
    )
    print(results2)
