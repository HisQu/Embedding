'''
Dieses Modul stellt Embedding Operationen zur Verfügung 
'''

import json
import sys
import os
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import numpy as np
import faiss
from pathlib import Path
import time
import math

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

def get_index_name_from_id(model_id: str) -> str:
    """
    Wandelt eine HuggingFace-Modell-ID in einen sauberen Dateinamen um,
    indem es Slashes durch Unterstriche ersetzt.
    """
    return model_id.replace("/", "_")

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
                index.add_with_ids(vector, int(key + '001'))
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

            faiss.write_index(index, str(index_path))
            print()

        else:
            print(f"File {i + 1}/{total_rg_files} (rg{n}.json): Already embedded. Skipping.")

    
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
    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'

    # Index laden oder erstellen
    if not index_path.exists():
        rg_list = get_rg_list(space)
        embed_regest(rg_list, model, model_name, resolved)
    index = faiss.read_index(str(index_path))

    # Finde die Sublemmas unseres Abfrageregests und deren Positionen im Vector Store raus
    # und hole die Vektoren für diese Sublemmata
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}
    
    # 2. Sammle erweiterte Informationen zu unseren Anfrage-Sublemmata (inkl. Textlänge)
    query_info = {}
    json_path_rg = RG_JSON_DIR / f'rg{int(input_id[1:3])}.json' # Lade die relevante rgX.json
    with open(json_path_rg, 'r', encoding='utf-8') as f:
        rg_data = json.load(f)
    
    query_sublemma_ids = finde_sublemma_ids(input_id, all_ids_list)
    query_header_text = rg_data.get(input_id, {}).get('header', {}).get('text', '')

    for sid in query_sublemma_ids:
        pos = id_to_pos.get(sid)        
        subentry_key = str(sid)[-3:].lstrip('0') # z.B. aus ...001 wird '1'
        subentry_text = rg_data.get(input_id, {}).get('subentries', {}).get(subentry_key, {}).get('text', '')
        full_text = query_header_text + subentry_text
        query_info[sid] = {
            'position': pos,
            'laenge': len(full_text)
        }
    
    positions = [id_to_pos[sid] for sid in query_sublemma_ids if sid in id_to_pos]
    inner_index = index.index
    query_vectors = np.array([inner_index.reconstruct(pos) for pos in positions])
   
    # Definiere den Suchraum mit einem Selektor
    space_prefixes = set(space)
    subset_ids = [sid for sid in all_ids_list if str(sid)[:-3] in space_prefixes]
    selector = faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))
    # Kleiner Puffer, weil wir evtl Lemmas doppelt finden, daher 5n
    k_search = n * 5
    params = faiss.SearchParametersIVF()
    params.sel = selector
    distances, ids = index.search(query_vectors, k=k_search, params=params)

    # Kombiniere, filtere und sortiere die Ergebnisse
    kombinierte_ergebnisse = {}
    query_ids_set = set(query_info.keys())
    
    # Ordne die Abfrage-IDs den Suchergebnissen zu
    query_ids_in_search_order = list(query_info.keys())

    for i in range(len(ids)): # i = Index des Anfrage-Sublemmas
        query_id = query_ids_in_search_order[i]
        query_laenge = query_info[query_id]['laenge']
        # Gewichtungsfaktor: längere Texte haben mehr Gewicht. +1 um log(1)=0 zu vermeiden.
        gewicht = 1 + math.log(query_laenge) if query_laenge > 0 else 1

        for j, neighbor_id in enumerate(ids[i]):
            if neighbor_id != -1 and neighbor_id not in query_ids_set:
                faiss_score = distances[i][j]
                gewichteter_score = faiss_score * gewicht
                
                # Behalte nur den höchsten gewichteten Score für jeden gefundenen Nachbarn
                if gewichteter_score > kombinierte_ergebnisse.get(neighbor_id, (0,0))[0]:
                    kombinierte_ergebnisse[neighbor_id] = (gewichteter_score, faiss_score)

    # Sortiere nach dem neuen gewichteten Score
    # Das Tupel ist (sublemma_id, (gewichteter_score, original_score))
    found_sublemmas = sorted(
        kombinierte_ergebnisse.items(), 
        key=lambda item: item[1][0], 
        reverse=True
    )
    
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
    # Definition der Modelle, für die Embeddings erstellt werden sollen
    models_to_process = [
        {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
        {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name': 'paraphrase-multilingual'},
        {'id': 'sentence-transformers/gbert-large-paraphrase-cosine', 'name': 'gbert-large-german'},
        {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name': 'paraphrase-multilingual-mpnet'},
        {'id': 'Praesidium/roberta-base-latin', 'name': 'roberta-base-latin'}
   ]
    '''
    # Überprüfen und Erstellen aller Indizes
    print("===== PHASE 1: ERSTELLE EMBEDDING-INDIZES =====")
    for model_info in models_to_process:
        print(f"\n--- Verarbeite Modell: {model_info['name']} ---")
        try:
            model = SentenceTransformer(model_info['id'])
            embed_regest(
                rg_list=range(1, 11), 
                model=model, 
                model_name=model_info['name'], 
                resolved=True
            )
        except Exception as e:
            print(f"!! Fehler bei der Verarbeitung von Modell {model_info['id']}: {e}")
    '''

    # Führe für jedes Modell die gleiche Suche durch und vergleiche die Performance
    print("\n\n===== PHASE 2: VERGLEICHE SUCH-PERFORMANCE ALLER MODELLE =====")

    VERGLEICHS_ID = '10100001'
    ANZAHL_TREFFER = 10
    VERGLEICHS_SUCHRAUM = [str(i) for i in range(10100001, 10302298)]

    for model_info in models_to_process:
        print(f"\n--- Starte Suche mit Modell: '{model_info['name']}' ---")
        
        try:
            start_zeit = time.time()
            
            # Lade das Modell für die Suche
            search_model = SentenceTransformer(model_info['id'])

            # Führe die Suche aus
            results = retrieve_top_examples(
                input_id=VERGLEICHS_ID, 
                model=search_model, 
                model_name=model_info['name'], 
                n=ANZAHL_TREFFER, 
                space=VERGLEICHS_SUCHRAUM, 
                resolved=True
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
