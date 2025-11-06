'''
This module provides embedding functionalities
'''

import json
import sys
import os
from pathlib import Path
import time
import numpy as np
import selection_logic
from search_classes import QueryInfo
from retrieve_top_examples import retrieve_top_n_ids
from selection_logic import selection_logic
import faiss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RG_EMBEDDED_DIR = PROJECT_ROOT / "RG_embedded"
RG_JSON_DIR = PROJECT_ROOT / "RG_data" / "rg_json"
SCRIPTS_DIR = PROJECT_ROOT / "RG_data" / "scripts"

def get_rg_data(input_id: str):
    '''Opens the regest volume containing the input_id'''
    rg_file_number = int(input_id[1:3]) # Extrahiert die Regest-Nummer (z.B. '1' aus '10100064')
    json_path_rg = RG_JSON_DIR / f'rg{rg_file_number}.json'
    with open(json_path_rg, 'r', encoding='utf-8') as f:
        rg_data = json.load(f)
    return rg_data

def is_valid_rg_id(input_id: str) -> bool:
    '''Checks whether a input_id is valid (part of a rg volume) and
    returns a bool.'''
    try:
        rg_data = get_rg_data(input_id)
        return input_id in rg_data
    except Exception:
        return False

def get_query_info_list(
    input_id: str,
    all_ids_list: list[int],
    id_to_pos: dict[int, int]
) -> list[QueryInfo]:
    '''
    Generates a list of QueryInfos. Each QueryInfo contains the ID,
    vectorstore position and length of a sublemma of the query lemma.

    :args:
    - input_id (str): ID of the query lemma
    - all_ids_list (list[int]): Contains all manually given IDs in the
    vectorstore
    - id_to_pos (dict[int]): Assigns each ID its index position
    
    :returns:
    list[QueryInfos]
    '''
    query_info_list: list[QueryInfo] = []

    # List of the ids of all sublemmas of the query lemma
    query_sublemma_ids = [
        stored_id for stored_id in all_ids_list
        if str(stored_id).startswith(input_id)
    ]

    rg_data = get_rg_data(input_id)
    query_header_text = rg_data.get(input_id, {}).get('header', {}).get('text', '')

    # Looks at each sublemma ID
    for sl_id in query_sublemma_ids:
        # pos is the vector store position
        pos = id_to_pos.get(sl_id)
        if pos is not None:
            # Reconstructs the key to find the subentries JSON position.
            if str(sl_id)[-3:] !='000': # Skips headers
                subentry_key = str(sl_id)[-3:].lstrip('0')
                subentry_text = rg_data.get(input_id, {}).get('subentries', {}).get(subentry_key, {}).get('text', '')
                full_text = str(query_header_text + subentry_text)
                query_info_list.append(QueryInfo(sl_id, pos, len(full_text)))

    return query_info_list

def get_vectorstore_selector(
    space: list[str]|None, all_ids_list: list[int]
    ) -> faiss.IDSelectorArray:
    '''
    Restricts the search space: As we are only interested in entries
    that are specified within the 'space' parameter, we only need to
    search a part of the vector store.
    
    :args:
    - space (list[str]|None): list of vector_ids we want to look at.
    If space = None all ids within the vector store will be searched.
    - all_ids_list (list[int]): list of all manually given ids in the
    vectorstore.
    
    :returns:
    faiss.IDSelectorArray
    Contains all ids from the index that should be looked at.
    '''
    if space is None:
        subset_ids = [sl_id for sl_id in all_ids_list]
    else:
        # subset_ids contains the subentries of all the lemmas specified
        # in space.
        space_prefixes = set(space)
        subset_ids = [sl_id for sl_id in all_ids_list if str(sl_id)[:-3] in space_prefixes]
    return faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))

def lemma_search(
    input_id: str,
    index_path: Path,
    n: int,
    search_space: list[str]|None = None
    ) -> list[tuple[str, float]]:
    '''
    Takes a lemma id and performs a similarity search on a vectorstore.
    Searches hits for each sublemma and selects the top n hits via a
    selection logic.
    
    :args:
    - input_id (str): lemma id, needs to be in the vectorstore
    If not: try sentence_search instead
    - index_path (Path): Path to the vectorstore
    - n (int): number of hits to return
    - search_space (list[str]|None): Ids within the store that
    should be looked at
    
    :returns:
    list[tuple[str, float]]
    Each tuple contains a found lemma and its similarity score
    '''
    # Loads the embedded data
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index-file not found under: {index_path}\n"
            f"Please generate the index by excecute the lemma_embedding script."
        )
    index = faiss.read_index(str(index_path))

    # Builds a dictionary, that enables assigning an ID to its index position
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    all_ids_list= list(map(int, all_ids_list))
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}

    # Checks whether the volume needs to be reembedded
    if int(input_id + '001') not in all_ids_list:
        if is_valid_rg_id(input_id):
            raise ValueError(
                f'ID {input_id} ist eine valide ID aber nicht im vector store enthalten. Versuche rg{int(input_id[1:3])} zu embedden.')
        else:
            raise ValueError(
                f'ID {input_id} scheint keine valide ID zu sein.')

    # Generating a vectorstore selector containing all ids that should be looked at
    selector = get_vectorstore_selector(search_space, all_ids_list)

    # Now we are creating a query_info_list, which contains information
    # about the query header and subentries
    query_info_list = get_query_info_list(input_id, all_ids_list, id_to_pos)

    sublemma_ids = [
        str(stored_id) for stored_id in all_ids_list
        if str(stored_id).startswith(input_id)
    ]

    # Searches for results for each of the query lemmas subentries
    results_per_query = retrieve_top_n_ids(sublemma_ids, index, n * 5, selector)

    # Selects the top n hits for the query lemma out of the subentry results
    results = selection_logic(input_id, query_info_list, results_per_query, n)
    
    return results.get_result()[:n]

if __name__ == "__main__":
    # Definition der Modelle, für die Embeddings erstellt werden sollen
    # models_to_process = [
    #     {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
    #     {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name': 'paraphrase-multilingual'},
    #     {'id': 'sentence-transformers/LaBSE', 'name': 'LaBSE'},
    #     {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name': 'paraphrase-multilingual-mpnet'},
    #     {'id': 'intfloat/multilingual-e5-large', 'name': 'multilingual-e5-large'},
    #     {'id': 'silencesys/paraphrase-xlm-r-multilingual-v1-fine-tuned-for-latin', 'name': 'paraphrase-multilingual-for-latin'},
    #     {'id': 'thenlper/gte-large', 'name': 'gte-large'}
    # ]
    
    models_to_process = [
        {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'}
    ]

    print("\n\n===== VERGLEICHE SUCH-PERFORMANCE ALLER MODELLE =====")
    VERGLEICHS_ID = '10300003'
    ANZAHL_TREFFER = 10
    VERGLEICHS_INPUT = [str(i) for i in range(10100001, 10102998)]

    for model_info in models_to_process:
        print(f"\n--- Starte Suche mit Modell: '{model_info['name']}' ---")

        try:
            start_zeit = time.time()
            
            model_name = model_info['name']
            res = 'resolved'
            INDEX_PATH  = RG_EMBEDDED_DIR / f'{model_name}_{res}'

            # Führe die Suche aus
            results = lemma_search(
                input_id=VERGLEICHS_ID,
                index_path=INDEX_PATH,
                n=ANZAHL_TREFFER,
                search_space=None,
            )

            end_zeit = time.time()
            dauer = end_zeit - start_zeit

            print(f"Top {ANZAHL_TREFFER} ähnliche Regesten für ID '{VERGLEICHS_ID}':")
            if results:
                for lemma_id, score in results:
                    # Der Score bei IndexFlatIP ist das innere Produkt, höhere Werte sind besser.
                    print(f"  Lemma-ID: {lemma_id:<10} | Ähnlichkeit: {score:.4f}")
            else:
                print("  Keine Ergebnisse gefunden.")

            print(f"-> Suche & Modell-Laden dauerten: {dauer:.2f} Sekunden")

        except Exception as e:
            print(f"!! Fehler bei der Beispielsuche mit Modell {model_info['id']}: {e}")