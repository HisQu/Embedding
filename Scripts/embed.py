'''
This module provides embedding functionalities
'''

import json
import sys
import os
import argparse
from pathlib import Path
import time
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import numpy as np
import faiss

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

def get_rg_list(inp: list[str]) -> list[int]:
    '''
    Nimmt eine Liste von Indize (str) und gibt die Liste der Regesten
    in denen die Einträge stehen zurück (int)
    '''
    rg_list = []
    for i in inp:
        if i[1:3] not in rg_list:
            rg_list.append(int(i[1:3]))
    return rg_list

def get_index_name_from_id(model_id: str) -> str:
    """
    Wandelt eine HuggingFace-Modell-ID in einen sauberen Dateinamen um,
    indem es Slashes durch Unterstriche ersetzt.
    """
    return model_id.replace("/", "_")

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
        if int(str(rg_keys[0]) + '000') not in all_ids:
            total_keys_in_file = len(rg_keys)
            for j, key in enumerate(rg_keys):
                # 1. Header mit ID ...000
                header_vector = model.encode(rg_data[key]['header'][text])
                header_vector = normalize(
                    np.array(header_vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                index.add_with_ids(header_vector, int(key + '000'))
                # 2. Sublemmata ab ...001 -> siehe padding bei k + 1
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
                    for k, subentry in enumerate(key_subentries):
                        full_text = rg_data[key]['header'][text] + rg_data[key]["subentries"][subentry][text]
                        vector = model.encode(str(full_text))

                        vector = normalize(
                            np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                        index.add_with_ids(vector, int(key + padding(k + 1)))                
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

def get_rg_data(input_id: str):
    # Opens the regest volume containing the input_id
    rg_file_number = int(input_id[1:3]) # Extrahiert die Regest-Nummer (z.B. '1' aus '10100064')
    json_path_rg = RG_JSON_DIR / f'rg{rg_file_number}.json'
    with open(json_path_rg, 'r', encoding='utf-8') as f:
        rg_data = json.load(f)
    return rg_data

def is_valid_rg_id(input_id: str) -> bool:
    # Checks whether a input_id is valid (part of a rg volume) and
    # returns a bool.
    try:
        rg_data = get_rg_data(input_id)
        return input_id in rg_data
    except:
        return False

def finde_sublemma_ids(lemma_id: str, all_index_ids: list[int]) -> list[int]:
    """
    Findet alle zugehörigen Sublemma-IDs für eine gegebene Lemma-ID.
    Beispiel: Für '10800004' findet es [10800004001, 10800004002].
    """
    return [
        stored_id for stored_id in all_index_ids
        if str(stored_id).startswith(lemma_id)
    ]

def get_vectorstore_selector(space: list[str]|None, all_ids_list: list[float]):
    '''
    Schränkt den Suchraum ein: Wir wollen nur die Regesten, 
    deren Lemma-IDs im 'space'-Parameter definiert sind durchsuchen.
    Die Zeile `str(sid)[:-3]` wandelt dafür eine lange Sublemma-ID
    (z.B. 10100001001) in ihre kurze Lemma-ID ('10100001') um.
    '''
    if space is None:
        subset_ids = [sid for sid in all_ids_list]
    else:
        space_prefixes = set(space)
        subset_ids = [sid for sid in all_ids_list if str(sid)[:-3] in space_prefixes]
    return faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))

def get_index(model_name: str, resolved: bool):
    '''
    Lädt die Vektor-Datenbank (Faiss-Index) für das ausgewählte Modell.
    Falls der Index nicht existiert, wird ein entsprechender Fehler geworfen.
    '''
    res = 'resolved' if resolved else 'unresolved'
    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index-Datei nicht gefunden unter: {index_path}\n"
            f"Bitte erstellen Sie den Index zuerst, indem Sie die embed_regest() Funktion ausführen."
        )
    return faiss.read_index(str(index_path))

def index_search(n: int, query_vectors, selector, index
                 ):
    '''
    Findet zu jedem der Vektoren die n änlichsten Vektoren innerhalb
    des Index. 
    Um sicherzustellen, dass nur Vektoren aus dem gewünschten Suchraum
    zurückgegeben werden wird der Index mithilfe von selector 
    gefiltert.
    '''
    params = faiss.SearchParametersIVF()
    params.sel = selector
    return index.search(query_vectors, k=n, params=params)

def process_results(
    query_info_list: list[dict[str, int]],
    ids, distances
    ) -> dict[int, list[dict[str, int|float]]]:
    '''
    Generates results_per_query: A dictionary which assigns the header
    as well as each of the sublemmatas their corresponding top hits and 
    similarity scores.
    '''
    results_per_query = {info['id']: [] for info in query_info_list}
    query_ids_set = {info['id'] for info in query_info_list}
    for i, info in enumerate(query_info_list):
        query_id = info['id']
        for j, neighbor_id in enumerate(ids[i]):
            # Filtering out hits that are part of our inquiry 
            if neighbor_id != -1 and neighbor_id not in query_ids_set:
                results_per_query[query_id].append({'id': neighbor_id, 'score': distances[i][j]})
    return results_per_query

def update_tuple(
    finale_ergebnisse_tuples: list[tuple[int, str, float]],
    lemma_id_str: str,
    sublemma_id_str: str,
    score: float
    ) -> list[tuple[int, str, float]]:
    '''
    Updates a tuple in case it is the new score is higher.
    '''
    neue_finale_ergebnisse_tuples: list[tuple[int, str, float]] = []
    for tupl in finale_ergebnisse_tuples:
        if tupl[0] == int(lemma_id_str) and tupl[2] < score:
            neue_finale_ergebnisse_tuples.append((int(lemma_id_str), sublemma_id_str, score))
        else:
            neue_finale_ergebnisse_tuples.append(tupl)
    return neue_finale_ergebnisse_tuples

def update_kandidaten_pool(
    kandidaten_pool: list[dict[str, str|float]],
    treffer: dict[str, int | float],
    query_laenge_gewicht: float
) -> list[dict[str, str|float]]:
    '''
    Updates a candidate by increasing the weighed score and replacing
    the original score in case it is lower than the hits score.
    '''
    neuer_kandidaten_pool: list[dict[str, str|float]] = []
    for kandidat in kandidaten_pool:
        if kandidat['lemma_id_str'] == str(treffer['id'])[:-3]:
            if float(kandidat['original_score']) > treffer['score']:
                sublemma_id_str = kandidat['sublemma_id_str']
                original_score = kandidat['original_score']
            else:
                sublemma_id_str = str(treffer['id'])[-3:].lstrip('0')
                if sublemma_id_str == "":
                    sublemma_id_str = 'Header'
                original_score = treffer['score']
            gewichteter_score = float(kandidat['gewichteter_score']) + treffer['score'] * query_laenge_gewicht
            neuer_kandidaten_pool.append({
                'lemma_id_str': kandidat['lemma_id_str'],
                'sublemma_id_str': sublemma_id_str,
                'original_score': original_score,
                'gewichteter_score': gewichteter_score
            })
        else:
            neuer_kandidaten_pool.append(kandidat)
    return neuer_kandidaten_pool

def selection_logic(
    query_info_list: list[dict[str, int]],
    results_per_query: dict[int, list[dict[str, int|float]]],
    n: int
    ) -> list[tuple[int, str, float]]:
    '''
    Generates a list containing the top n similarity hits for a set of
    queries, the headers or the sublemmas which had the greatest
    similarity to these hits and the corresponding similarities in a
    two step selection procedure.
    
    ### Level 1 Guaranteed representation ('One Shot Rule')
    Each sublemma, beginning with the first in the list gets the chance
    to contribute its best hit in case that it has not yet been
    contributed. \n
    The similarity of a hit is updated in case there is a sublemma
    which also calls it as a best hit that has a greater similarity.
    Breaks in case the length of the generated list of hits is greater
    than n.

    ### Level 2 Proportional filling of the remaining spaces
    If the length of the list generated in level 1 is smaller than n,
    a list of candidates containing all remaining hit lemmas is
    created. Each lemma gets a weighed score which is the sum of
    len(sublemma) * similarity_score for each sublemma which has the
    lemma as a result. 
    The candidates with the heighest scores fill up the remaining
    spots in the return list.
    
    Args:
        query_info_list (list[dict[str, int]]):
            Contains the vector ID of the header and each of the
            sublemmas.\n
            [{'id': \\<id_number>, 'laenge': <len(Header) + len(sublemma)>}]
        results_per_query (dict[int, list[dict[str, int|float]]]):
            List of dictionaries which contain a sublemma and its hits.
            The list is ordered by len(sublemma).\n
            {\\<sublemma_id>: [{'id': <match_id>, 'score': <match_score>}]}
        n (int):
            Number of hits to return
    Returns:
        list[tuple[int, str, float]]\n
        Each tuple contains a regest Id (int), the most similar
        sublemma and the similarity score of the regest.
    '''
    ### Auswahl-Logik Stufe 1: Garantierte Repräsentation ("Ein-Schuss-Regel")
    # Um Vielfalt zu sichern, erhält jeder unserer Sublemmata (der wichtigste zuerst)
    # die Chance, seinen besten, noch nicht gewählten Treffer zur finalen Liste beizusteuern.
    finale_ergebnisse_tuples: list[tuple[int, str, float]] = []
    gesehene_lemmas = set()
    verwendete_sublemma_treffer = set()
    
    # Priorisiert die Sublemmata: Längere (informationsreichere) Texte gelten als wichtiger.
    query_info_list.sort(key=lambda x: x['laenge'], reverse=True)

    for query_info in query_info_list:
        if not results_per_query[query_info['id']]:
            continue

        # Nimmt den besten Treffer dieses Sublemmatas.
        top_treffer = results_per_query[query_info['id']][0]
        verwendete_sublemma_treffer.add(top_treffer['id'])

        # Wandelt die gefundene Sublemma-ID in die Lemma-ID um (z.B. ...001 -> ...).
        lemma_id_str = str(top_treffer['id'])[:-3]
        sublemma_id_str = str(top_treffer['id'])[-3:].lstrip('0')
        if sublemma_id_str == "":
            sublemma_id_str = 'Header'

        # Stellt sicher, dass wir jedes gefundene Lemma nur einmal hinzufügen.
        if lemma_id_str not in gesehene_lemmas:
            if len(finale_ergebnisse_tuples) < n:
                finale_ergebnisse_tuples.append(
                    (int(lemma_id_str), sublemma_id_str, top_treffer['score']))
                gesehene_lemmas.add(lemma_id_str)
        else:
            finale_ergebnisse_tuples = update_tuple(
                finale_ergebnisse_tuples, lemma_id_str,sublemma_id_str, top_treffer['score'])

    ### Auswahl-Logik Stufe 2: Proportionales Auffüllen der Restplätze
    # Falls nach Stufe 1 noch Plätze frei sind, werden diese gewichtet aufgefüllt,
    # um die wichtigsten Anfrage-Sublemmata stärker zu berücksichtigen.
    if len(finale_ergebnisse_tuples) < n:
        # Erstellt einen Pool aus allen verbleibenden Treffern aller Suchen.
        kandidaten_pool: list[dict[str, str|float]] = []
        kandidaten: list[str] = []
        for query_info in query_info_list:
            # Das Gewicht eines Treffers hängt von der Länge des Untereintrags ab, der ihn gefunden hat.
            query_laenge_gewicht = query_info['laenge']
            for treffer in results_per_query[query_info['id']][1:]:
                lemma_id_str = str(treffer['id'])[:-3]
                sublemma_id_str = str(treffer['id'])[-3:].lstrip('0')
                if sublemma_id_str == "":
                    sublemma_id_str = 'Header'

                if lemma_id_str in gesehene_lemmas:
                    finale_ergebnisse_tuples = update_tuple(
                        finale_ergebnisse_tuples,lemma_id_str,
                        sublemma_id_str, top_treffer['score'])
                elif lemma_id_str not in kandidaten:
                    # Der gewichtete Score kombiniert die ursprüngliche Ähnlichkeit mit der Wichtigkeit des "Finders".
                    gewichteter_score = treffer['score'] * query_laenge_gewicht
                    kandidaten_pool.append({
                        'lemma_id_str': str(treffer['id'])[:-3],
                        'sublemma_id_str': str(treffer['id'])[-3:].lstrip('0'),
                        'original_score': treffer['score'],
                        'gewichteter_score': gewichteter_score
                    })
                    kandidaten += [lemma_id_str]
                else:
                    kandidaten_pool = update_kandidaten_pool(
                        kandidaten_pool, treffer, query_laenge_gewicht)

        # Sortiert alle verbleibenden Kandidaten global nach ihrer gewichteten Relevanz.
        kandidaten_pool.sort(key=lambda x: x['gewichteter_score'], reverse=True)

        # Füllt die finale Ergebnisliste mit den besten Kandidaten aus dem gewichteten Pool auf.
        for kandidat in kandidaten_pool:
            if len(finale_ergebnisse_tuples) >= n:
                break
            if kandidat['lemma_id_str'] not in gesehene_lemmas:
                finale_ergebnisse_tuples.append((int(kandidat['lemma_id_str']), str(kandidat['sublemma_id_str']), float(kandidat['original_score'])))
                gesehene_lemmas.add(kandidat['lemma_id_str'])
    finale_ergebnisse_tuples.sort(key=lambda x: x[2], reverse=True)
    return finale_ergebnisse_tuples

def retrieve_top_similar_ids(
    input_id: str,
    model_name: str,
    n: int,
    space: list[str]|None = None,
    resolved: bool = True,
    search_type: str = "all"
) -> list[tuple[int, str, float]]:
    '''
    Retrieves the top-N most similar entries to a given lemma id from
    the specified search space.
    
    This method treats each subentry (sublemma) of the inquiry ID as
    as its own search vector. 
    
    The found results are merged in
    selection_logic()
    
    Args:
        input_id (int):
            The regest ID for which to find similar entries.
        model_name (str):
            The name of the embedding model.
        n (int):
            The number of top matches to return.
        space (list[str] | None, optional):
            A list of record IDs defining the search space. 
            If None, all records are searched.
        resolved (bool, optional):
            If True, uses the version of the records with expanded
            abbreviations.
        search_type (str, optional):
            Defines which part of the record to search:
            - "all": combined headers and lemmas (default).
            - "header": headers only (not yet implemented).
            - "lemma": lemmas only (not yet implemented).
    Returns:
        list[tuple[int, str, float]]\n
        A list of tuples `(ID, most similar sublemma,  similarity)`
        for the top-N matches.
    '''
    # Laden der eingebetteten Regesten in einen Index
    index = get_index(model_name, resolved)

    # Baut ein Nachschlage Dictionary, um schnell von einer ID zu ihrer Position im Index zu kommen.
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}

    if int(input_id) not in all_ids_list:
        if is_valid_rg_id(input_id):
            raise ValueError(
                f'ID {input_id} ist eine valide ID aber nicht im vector store enthalten. Versuche rg{int(input_id[1:3])} zu embedden.')
        else:
            raise ValueError(
                f'ID {input_id} scheint keine valide ID zu sein.')

    # Um die Wichtigkeit der Sublemmata zu bestimmen, laden wir ihre Textdaten.
    rg_data = get_rg_data(input_id)

    # Sammelt alle Sublemmata der angefragten Haupt-ID.
    # Die Textlänge dient als Maß für die "Wichtigkeit" eines Sublemmas.
    query_info_list = []
    query_sublemma_ids = finde_sublemma_ids(input_id, all_ids_list)
    query_header_text = rg_data.get(input_id, {}).get('header', {}).get('text', '')
    for sid in query_sublemma_ids:
        pos = id_to_pos.get(sid)
        if pos is not None:
            # Rekonstruiert den Schlüssel, um den Text des Sublemmas in der JSON zu finden.
            if str(sid)[-3:] =='000':
                full_text = query_header_text
            else:
                subentry_key = str(sid)[-3:].lstrip('0')
                subentry_text = rg_data.get(input_id, {}).get('subentries', {}).get(subentry_key, {}).get('text', '')
                full_text = query_header_text + subentry_text
            query_info_list.append({'id': sid, 'position': pos, 'laenge': len(full_text)})

    if not query_info_list: 
        return []

    # Holt die Vektor-Repräsentationen für unsere priorisierten Sublemmata.
    positions = [info['position'] for info in query_info_list]
    inner_index = index.index
    query_vectors = np.array([inner_index.reconstruct(pos) for pos in positions])

    # Schränkt den Suchraum ein: Wir durchsuchen nur die Regesten, deren Lemma-IDs im 'space'-Parameter definiert sind.
    # Die Zeile `str(sid)[:-3]` wandelt dafür eine lange Sublemma-ID (z.B. 10100001001) in ihre kurze Lemma-ID ('10100001') um.
    selector = get_vectorstore_selector(space, all_ids_list)

    # Führt die Suche für alle unsere Sublemmata gleichzeitig aus (Batch-Suche).
    # Wir holen uns einen großen Pool an Kandidaten (k_search), um genug Material für die anschließende Filterung zu haben.
    k_search = n * 5
    distances, ids = index_search(k_search, query_vectors, selector, index)

    # Die rohen Faiss-Ergebnisse werden nun für jeden unserer Sublemmata getrennt aufbereitet.
    results_per_query = process_results(query_info_list, ids, distances)
    finale_ergebnisse_tuples = selection_logic(query_info_list, results_per_query, n)

    return finale_ergebnisse_tuples[:n]

def retrieve_top_similar_ids_dict(
    inp: list[str],
    model_name: str,
    n: int,
    resolved: bool,
    space: list[str],
    search_type: str = "all"
) -> dict[str, list[tuple[int, str, float]]]:
    '''
    Wrapper-Funktion, die eine Liste von Inputs (IDs oder Sätze) verarbeitet,
    indem sie für jeden Input `retrieve_top_examples` aufruft.
    '''
    top_examples = {}
    for i in inp:
        top_examples[i] = (retrieve_top_similar_ids(
            i, model_name, n, space, resolved, search_type))
    return top_examples

def retrieve_top_similar_ids_to_sentence(
    input_sentence: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str]|None = None,
    resolved: bool = True
) -> list[tuple[int, str, float]]:
    """
    Retrieve the top-N most similar entries to a given sentence from
    the specified search space.
    The found results are merged via selection_logic()

    Args:
        input_sentence (str):
            The sentence for which to find similar entries.
        model (SentenceTransformer):
            The embedding model to use for similarity computation.
        model_name (str):
            The name of the embedding model.
        n (int):
            The number of top matches to return.
        space (list[str] | None, optional):
            A list of record IDs defining the search space. If None,
            all records are searched.
        resolved (bool, optional):
            If True, uses the version of the records with expanded
            abbreviations.

    Returns:
        list[tuple[int, str, float]]\n
        A list of tuples `(ID, most similar sublemma, similarity)`
        for the top-N matches.
    """
    # Laden der eingebetteten Regesten in einen Index
    index = get_index(model_name, resolved)

    # Baut ein Nachschlage Dictionary, um schnell von einer ID zu ihrer Position im Index zu kommen.
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    
    # Encodiert input_sentence
    vector = model.encode(input_sentence)
    vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')

    # Einschränkung des Suchraums
    selector = get_vectorstore_selector(space, all_ids_list)

    # Durchsuchen des durch selector eingeschränkten Suchraums
    k_search = 5 * n
    distances, ids = index_search(k_search, vector, selector, index)
    
    query_info_list = [{'id': 1, 'laenge': len(input_sentence)}]

    results_per_query = process_results(query_info_list, ids, distances)
    
    # Bestimmen der Top n Ergebnisse mithilfe selection_logic()
    finale_ergebnisse_tuples = selection_logic(query_info_list, results_per_query, n)
    return finale_ergebnisse_tuples[:n]

def retrieve_top_similar_ids_to_sentence_dict(
    inp: list[str],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str]|None = None,
    resolved: bool = True
) -> dict[str, list[tuple[int, float]]]:
    '''
    Wrapper-Funktion, die eine Liste von Inputs (IDs oder Sätze) verarbeitet,
    indem sie für jeden Input `retrieve_top_examples` aufruft.
    '''
    top_examples = {}
    for i in inp:
        top_examples[i] = (retrieve_top_similar_ids_to_sentence(
            i, model, model_name, n, space, resolved))
    return top_examples

parser = argparse.ArgumentParser()

parser.add_argument("--method", choices=["retrieve_top_similar_ids"], help="Options: retrieve_top_similar_ids")



# sample usage
# embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')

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
    # Überprüfen und Erstellen aller Indizes
    # print("===== PHASE 1: ERSTELLE EMBEDDING-INDIZES =====")
    # for model_info in models_to_process:
    #     print(f"\n--- Verarbeite Modell: {model_info['name']} ---")
    #     try:
    #         model = SentenceTransformer(model_info['id'])
    #         embed_regest(
    #             rg_list=range(1, 11),
    #             model=model, 
    #             model_name=model_info['name'], 
    #             resolved=True
    #         )
    #     except Exception as e:
    #         print(f"!! Fehler bei der Verarbeitung von Modell {model_info['id']}: {e}")


    # Führe für jedes Modell die gleiche Suche durch und vergleiche die Performance
    print("\n\n===== PHASE 2: VERGLEICHE SUCH-PERFORMANCE ALLER MODELLE =====")
    VERGLEICHS_ID = '10300003'
    # VERGLEICHS_SENTENCE = 'Albertns el. Ratisbon. oblig. p.  Johannis Walecz, can. ecclesia Ratisbon., super com. et 5 minuta servitia  cum prorog. terminus solut. ad 1 annus propter incertitudinem taxe 14 dec. 1409 O 56 64v.'
    VERGLEICHS_SENTENCE = 'Adulphus (Adolfus) episcopus Spiren. facultas conferendi hac vice persone idonee decanatum ecclesia Magunt. vac.  per mortis Henrici Beyer 16 september 79, procedendi et inquirendi contra adherens; adherentes Barth., eosdem beneficiis privandi necnon aliis eadem benef. conferendi 18 september 1379 A 219 341-343 215 134 204.'
    ANZAHL_TREFFER = 10
    VERGLEICHS_INPUT = [str(i) for i in range(10100001, 10102998)]

    for model_info in models_to_process:
        print(f"\n--- Starte Suche mit Modell: '{model_info['name']}' ---")

        try:
            start_zeit = time.time()

            # Lade das Modell für die Suche
            search_model = SentenceTransformer(model_info['id'])

            # Führe die Suche aus
            results = retrieve_top_similar_ids(
                input_id=VERGLEICHS_ID,
                model_name=model_info['name'],
                n=ANZAHL_TREFFER,
                space=VERGLEICHS_INPUT,
                resolved=True
            )

            end_zeit = time.time()
            dauer = end_zeit - start_zeit

            print(f"Top {ANZAHL_TREFFER} ähnliche Regesten für ID '{VERGLEICHS_ID}':")
            if results:
                for lemma_id, sublemma_number, score in results:
                    # Der Score bei IndexFlatIP ist das innere Produkt, höhere Werte sind besser.
                    print(f"  Lemma-ID: {lemma_id:<10} | Wichtiges Sublemma: {sublemma_number} | Ähnlichkeit: {score:.4f}")
            else:
                print("  Keine Ergebnisse gefunden.")

            print(f"-> Suche & Modell-Laden dauerten: {dauer:.2f} Sekunden")

        except Exception as e:
            print(f"!! Fehler bei der Beispielsuche mit Modell {model_info['id']}: {e}")
