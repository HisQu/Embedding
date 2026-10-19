'''
This module provides embedding functionalities
'''

import json
import sys
import os
from pathlib import Path
import time
import numpy as np
from .selection_logic import selection_logic
from .search_classes import QueryInfo, SimilaritySearchResults, Hit
from .retrieve_top_examples import retrieve_top_n_ids
import faiss
from MongoDBAPI.RG_raw import get_regest_raw_by_regest_id

async def get_query_info_list(
    input_id: str,
    all_ids_list: list[int],
    id_to_pos: dict[int, int]
) -> list[QueryInfo]:
    '''
    Creates QueryInfo list for ranking logic using MongoDB data.
    '''
    query_info_list: list[QueryInfo] = []
    
    # Find all vector IDs that belong to this regest
    query_sublemma_ids = [
        stored_id for stored_id in all_ids_list
        if str(stored_id).startswith(input_id)
    ]
    
    # fetch regest data from MongoDB
    # should we return an error if not found?
    regest = await get_regest_raw_by_regest_id(input_id)
    if not regest:
        return query_info_list
    
    
    query_header_text = regest.header
    subentries = regest.subentries or []
    
    # Process each vector ID for this regest
    for sl_id in query_sublemma_ids:
        pos = id_to_pos.get(sl_id)
        if pos is not None:
            # Reconstructs the key in order to find the sublemma text in the data. We have to
            # subtract -1 from the index since subentries in the DB are 0-based indexed lists.
            suffix = str(sl_id)[-3:]
            if suffix != '000':
                subentry_index = int(suffix.lstrip('0')) - 1
                # Should never fail if we encode like given in lemma_embedding but just to be safe
                if 0 <= subentry_index < len(subentries):
                    subentry_text = subentries[subentry_index]
                    full_text = query_header_text + " " + subentry_text
                    query_info_list.append(QueryInfo(sl_id, pos, len(full_text)))

    return query_info_list

def get_vectorstore_selector(
    space: list[str]|None, all_ids_list: list[int]
    ) -> faiss.IDSelectorArray:
    '''
    Schränkt den Suchraum ein: Wir wollen nur die Regesten, 
    deren Lemma-IDs im 'space'-Parameter definiert sind durchsuchen.
    Die Zeile `str(sl_id)[:-3]` wandelt dafür eine lange Sublemma-ID
    (z.B. 10100001001) in ihre kurze Lemma-ID ('10100001') um.
    '''
    if space is None:
        subset_ids = [sl_id for sl_id in all_ids_list]
    else:
        space_prefixes = set(space)
        subset_ids = [sl_id for sl_id in all_ids_list if str(sl_id)[:-3] in space_prefixes]
    return faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))

def get_results(
    results_per_query: list[SimilaritySearchResults],
    input_id: str,
    n: int
    ) -> SimilaritySearchResults:
    similarity_search_results = SimilaritySearchResults(input_id)
    for result in results_per_query:
        for hit in result.results_list:
            similarity_search_results.update_subentry(Hit(hit.result_id[:-3], hit.score, hit.result_id[-3:].lstrip('0')))
    similarity_search_results.sort_self(n)

    return similarity_search_results

async def search_lemma(
    input_id: str,
    n: int,
    vs_path: str | Path,
    search_space: list[str]|None = None,
    return_lemma = True
    ) -> SimilaritySearchResults:
    '''
    Performs semantic similarity search using MongoDB as data backend.
    Takes a lemma id and performs an index.search() on the vectorstore.
    Searches hits for each sublemma and either selects the top n hits
    via a selection logic or just returns the top n most similar
    sublemmas.
    
    Args:
        input_id (str): lemma id, needs to be in the vectorstore.\nIf not: try sentence_search instead
        vs_path (str): Path to the vectorstore, for example: "src/RG_embedded/all-mpnet-base-v2_resolved"
        n (int): number of hits to return
        search_space (list[str] |None): Ids within the store that should be looked at
        return_lemma (bool): Determines whether results are treated like lemmas or sentences
    
    Returns:
        SimilaritySearchResults: Contains a list[tuple[str, str, float]]
        Each tuple contains a lemma, its subentry that produced the similarity score as well as the score
    '''
    index_path = Path(vs_path)
    
    # Load FAISS index
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index file not found: {index_path}\n"
            f"Please generate the index using the lemma_embedding script."
        )
    index = faiss.read_index(vs_path)

    # Builds a dictionary, that enables assigning an ID to its index position
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    all_ids_list = list(map(int, all_ids_list))
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}

    # Validate input regest exists in vectorstore
    if int(input_id + '001') not in all_ids_list:
        if await get_regest_raw_by_regest_id(input_id):
            raise ValueError(
                f'ID {input_id} is valid but not in vector store. Please embed rg{int(input_id[1:3])}.'
            )
        else:
            raise ValueError(
                f'ID {input_id} does not appear to be valid.'
            )
    
    # Generating a vectorstore selector containing all ids that should be looked at
    selector = get_vectorstore_selector(search_space, all_ids_list)

    # Now we are creating a query_info_list, which contains information
    # about the query header and subentries
    query_info_list = await get_query_info_list(input_id, all_ids_list, id_to_pos)

    sublemma_ids = [
        str(stored_id) for stored_id in all_ids_list
        if str(stored_id).startswith(input_id)
    ]
    
    # Searches for results for each of the query lemmas subentries
    results_per_query = retrieve_top_n_ids(sublemma_ids, index, n * 5, selector)
    
    
    if return_lemma:
        # Selects the top n hits for the query lemma out of the
        # subentry results using selection_logic()
        similarity_search_results = selection_logic(
            input_id, query_info_list, results_per_query, n
        )
    
    else:
        # Selects the top n hits found for the query lemma. Contains
        # each subentry max one time, with its highest score 
        similarity_search_results = get_results(
            results_per_query, input_id, n
        )
        

    return similarity_search_results

if __name__ == "__main__":
    pass
    # # Definition of the models used to search for entries
    # models_to_process = [
    #     {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
    #     {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name': 'paraphrase-multilingual'},
    #     {'id': 'sentence-transformers/LaBSE', 'name': 'LaBSE'},
    #     {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name': 'paraphrase-multilingual-mpnet'},
    #     {'id': 'intfloat/multilingual-e5-large', 'name': 'multilingual-e5-large'},
    #     {'id': 'silencesys/paraphrase-xlm-r-multilingual-v1-fine-tuned-for-latin', 'name': 'paraphrase-multilingual-for-latin'},
    #     {'id': 'thenlper/gte-large', 'name': 'gte-large'}
    # ]

    # print("\n\n===== VERGLEICHE SUCH-PERFORMANCE ALLER MODELLE =====")
    # VERGLEICHS_ID = '10300003'
    # ANZAHL_TREFFER = 10
    # VERGLEICHS_INPUT = [str(i) for i in range(10100001, 10102998)]

    # for model_info in models_to_process:
    #     print(f"\n--- Starte Suche mit Modell: '{model_info['name']}' ---")

    #     try:
    #         start_zeit = time.time()
            
    #         model_name = model_info['name']
    #         res = 'resolved'
    #         INDEX_PATH  = RG_EMBEDDED_DIR / f'{model_name}_{res}'

    #         # Führe die Suche aus
    #         results = lemma_search(
    #             input_id=VERGLEICHS_ID,
    #             index_path=INDEX_PATH,
    #             n=ANZAHL_TREFFER,
    #             search_space=VERGLEICHS_INPUT,
    #         )

    #         end_zeit = time.time()
    #         dauer = end_zeit - start_zeit

    #         print(f"Top {ANZAHL_TREFFER} ähnliche Regesten für ID '{VERGLEICHS_ID}':")
    #         if results:
    #             for lemma_id, score in results:
    #                 # Der Score bei IndexFlatIP ist das innere Produkt, höhere Werte sind besser.
    #                 print(f"  Lemma-ID: {lemma_id:<10} | Ähnlichkeit: {score:.4f}")
    #         else:
    #             print("  Keine Ergebnisse gefunden.")

    #         print(f"-> Suche & Modell-Laden dauerten: {dauer:.2f} Sekunden")

    #     except Exception as e:
    #         print(f"!! Fehler bei der Beispielsuche mit Modell {model_info['id']}: {e}")
