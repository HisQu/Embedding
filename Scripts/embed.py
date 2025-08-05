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
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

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
    Außerdem gibt es eine Konsolenausgabe, die den Fortschritt
    des Embeddings anzeigt.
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

        first_file_path = RG_JSON_DIR / f"rg{rg_list[0]}.json"
        with open(first_file_path, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)

        first_entry_key = list(sample_data.keys())[0]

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

    
def retrieve_top_examples_list(
    input: list[str],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    resolved: bool,
    space: list[str],
    search_type: str = "all"
) -> list[list[tuple[int, float]]]:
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

def get_reduced_vectorstore(space: list[str], all_ids_list: list[float]):
    '''
    Schränkt den Suchraum ein: Wir durchsuchen nur die Regesten, 
    deren Lemma-IDs im 'space'-Parameter definiert sind.
    Die Zeile `str(sid)[:-3]` wandelt dafür eine lange Sublemma-ID
    (z.B. 10100001001) in ihre kurze Lemma-ID ('10100001') um.
    '''
    if space == None:
        subset_ids = [sid for sid in all_ids_list]
    else:
        space_prefixes = set(space)
        subset_ids = [sid for sid in all_ids_list if str(sid)[:-3] in space_prefixes]
    return faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))

def rte_id(
    input_id: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str] = None,
    resolved: bool = True,
    search_type: str = "all"
) -> list[tuple[int, float]]:
    '''
    Bestimmt für eine einzelne eingegebene Regest ID die n ähnlichsten 
    Einträge aus dem definierten Suchraum (`space`).
    Rückgabe: Eine Liste von Tupeln `(ID, Ähnlichkeit)` für die Top-n-Treffer.
    '''
    # Lädt die Vektor-Datenbank (Faiss-Index) für das ausgewählte Modell.
    # Falls der Index nicht existiert, wird ein entsprechender Fehler geworfen.
    res = 'resolved' if resolved else 'unresolved'
    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index-Datei nicht gefunden unter: {index_path}\n"
            f"Bitte erstellen Sie den Index zuerst, indem Sie die embed_regest() Funktion ausführen."
        )
    index = faiss.read_index(str(index_path))

    # Baut ein Nachschlage Dictionary, um schnell von einer ID zu ihrer Position im Index zu kommen.
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    id_to_pos = {id_val: i for i, id_val in enumerate(all_ids_list)}

    # Um die Wichtigkeit der Sublemmata zu bestimmen, laden wir ihre Textdaten.
    rg_file_number = int(input_id[1:3]) # Extrahiert die Regest-Nummer (z.B. '1' aus '101...')
    json_path_rg = RG_JSON_DIR / f'rg{rg_file_number}.json'
    with open(json_path_rg, 'r', encoding='utf-8') as f:
        rg_data = json.load(f)
    
    # Sammelt alle Sublemmata der angefragten Haupt-ID.
    # Die Textlänge dient als Maß für die "Wichtigkeit" eines Sublemmas.
    query_info_list = []
    query_sublemma_ids = finde_sublemma_ids(input_id, all_ids_list)
    query_header_text = rg_data.get(input_id, {}).get('header', {}).get('text', '')
    for sid in query_sublemma_ids:
        pos = id_to_pos.get(sid)
        if pos is not None:
            # Rekonstruiert den Schlüssel, um den Text des Sublemmas in der JSON zu finden.
            subentry_key = str(sid)[-3:].lstrip('0') or '1'
            subentry_text = rg_data.get(input_id, {}).get('subentries', {}).get(subentry_key, {}).get('text', '')
            full_text = query_header_text + subentry_text
            query_info_list.append({'id': sid, 'position': pos, 'laenge': len(full_text)})
    
    # Priorisiert die Sublemmata: Längere (informationsreichere) Texte gelten als wichtiger.
    query_info_list.sort(key=lambda x: x['laenge'], reverse=True)
    if not query_info_list: return []

    # Holt die Vektor-Repräsentationen für unsere priorisierten Sublemmata.
    positions = [info['position'] for info in query_info_list]
    inner_index = index.index
    query_vectors = np.array([inner_index.reconstruct(pos) for pos in positions])

    # Schränkt den Suchraum ein: Wir durchsuchen nur die Regesten, deren Lemma-IDs im 'space'-Parameter definiert sind.
    # Die Zeile `str(sid)[:-3]` wandelt dafür eine lange Sublemma-ID (z.B. 10100001001) in ihre kurze Lemma-ID ('10100001') um.
    selector = get_reduced_vectorstore(space, all_ids_list)
    
    # Führt die Suche für alle unsere Sublemmata gleichzeitig aus (Batch-Suche).
    # Wir holen uns einen großen Pool an Kandidaten (k_search), um genug Material für die anschließende Filterung zu haben.
    k_search = n * 5 
    params = faiss.SearchParametersIVF()
    params.sel = selector
    distances, ids = index.search(query_vectors, k=k_search, params=params)

    # Die rohen Faiss-Ergebnisse werden nun für jeden unserer Sublemmata getrennt aufbereitet.
    results_per_query = {info['id']: [] for info in query_info_list}
    query_ids_set = {info['id'] for info in query_info_list}
    for i, info in enumerate(query_info_list):
        query_id = info['id']
        for j, neighbor_id in enumerate(ids[i]):
            # Wir filtern Treffer heraus, die zu unserem eigenen Anfrage-Regest gehören.
            if neighbor_id != -1 and neighbor_id not in query_ids_set:
                results_per_query[query_id].append({'id': neighbor_id, 'score': distances[i][j]})

    ### Auswahl-Logik Stufe 1: Garantierte Repräsentation ("Ein-Schuss-Regel")
    # Um Vielfalt zu sichern, erhält jeder unserer Sublemmata (der wichtigste zuerst)
    # die Chance, seinen besten, noch nicht gewählten Treffer zur finalen Liste beizusteuern.
    finale_ergebnisse_tuples = []
    gesehene_lemmas = set()
    verwendete_sublemma_treffer = set()
    for query_info in query_info_list:
        if len(finale_ergebnisse_tuples) >= n: break
        if not results_per_query[query_info['id']]: continue
        
        # Nimmt den besten Treffer dieses Sublemmatas.
        top_treffer = results_per_query[query_info['id']][0]
        verwendete_sublemma_treffer.add(top_treffer['id'])

        # Wandelt die gefundene Sublemma-ID in die Lemma-ID um (z.B. ...001 -> ...).
        lemma_id_str = str(top_treffer['id'])[:-3]
        
        # Stellt sicher, dass wir jedes gefundene Lemma nur einmal hinzufügen.
        if lemma_id_str not in gesehene_lemmas:
            finale_ergebnisse_tuples.append((int(lemma_id_str), top_treffer['score']))
            gesehene_lemmas.add(lemma_id_str)

    ### Auswahl-Logik Stufe 2: Proportionales Auffüllen der Restplätze
    # Falls nach Stufe 1 noch Plätze frei sind, werden diese gewichtet aufgefüllt,
    # um die wichtigsten Anfrage-Sublemmata stärker zu berücksichtigen.
    if len(finale_ergebnisse_tuples) < n:
        # Erstellt einen Pool aus allen verbleibenden Treffern aller Suchen.
        kandidaten_pool = []
        for query_info in query_info_list:
            # Das Gewicht eines Treffers hängt von der Länge des Untereintrags ab, der ihn gefunden hat.
            query_laenge_gewicht = query_info['laenge']
            for treffer in results_per_query[query_info['id']][1:]:
                if treffer['id'] not in verwendete_sublemma_treffer:
                    # Der gewichtete Score kombiniert die ursprüngliche Ähnlichkeit mit der Wichtigkeit des "Finders".
                    gewichteter_score = treffer['score'] * query_laenge_gewicht
                    kandidaten_pool.append({
                        'lemma_id_str': str(treffer['id'])[:-3],
                        'original_score': treffer['score'],
                        'gewichteter_score': gewichteter_score
                    })
                    verwendete_sublemma_treffer.add(treffer['id'])
        
        # Sortiert alle verbleibenden Kandidaten global nach ihrer gewichteten Relevanz.
        kandidaten_pool.sort(key=lambda x: x['gewichteter_score'], reverse=True)

        # Füllt die finale Ergebnisliste mit den besten Kandidaten aus dem gewichteten Pool auf.
        for kandidat in kandidaten_pool:
            if len(finale_ergebnisse_tuples) >= n: break
            if kandidat['lemma_id_str'] not in gesehene_lemmas:
                finale_ergebnisse_tuples.append((int(kandidat['lemma_id_str']), kandidat['original_score']))
                gesehene_lemmas.add(kandidat['lemma_id_str'])

    return finale_ergebnisse_tuples[:n]

def rte_sentence(
    input_sentence: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str]|None = None,
    resolved: bool = True,
    search_type: str = "all"
) -> list[tuple[int, float]]:
    '''
    Bestimmt für einen einzelnen eingegebenen Satz die n ähnlichsten 
    Einträge aus dem definierten Suchraum (`space`).
    Rückgabe: Eine Liste von Tupeln `(ID, Ähnlichkeit)` für die Top-n-Treffer.
    '''
    # Lädt die Vektor-Datenbank (Faiss-Index) für das ausgewählte Modell.
    # Falls der Index nicht existiert, wird ein entsprechender Fehler geworfen.
    res = 'resolved' if resolved else 'unresolved'
    index_path = RG_EMBEDDED_DIR / f'{model_name}_{res}'
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index-Datei nicht gefunden unter: {index_path}\n"
            f"Bitte erstellen Sie den Index zuerst, indem Sie die embed_regest() Funktion ausführen."
        )
    index = faiss.read_index(str(index_path))

    # Baut ein Nachschlage Dictionary, um schnell von einer ID zu ihrer Position im Index zu kommen.
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    
    # Encodiert input_sentence
    vector = model.encode(input_sentence)
    vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')

    # Einschränkung des Suchraums
    selector = get_reduced_vectorstore(space, all_ids_list)

    params = faiss.SearchParametersIVF()
    params.sel = selector
    distances, ids = index.search(vector, k=n, params=params)
    
    # Ergebnisse bestimmen
    finale_ergebnisse_tuples = []
    for id_, dist in zip(ids[0], distances[0]):
        if id_ != -1:
            finale_ergebnisse_tuples.append((id_, dist))

    finale_ergebnisse_tuples.sort(key=lambda x: x[1], reverse=True)
    return finale_ergebnisse_tuples[:n]
    

def retrieve_top_examples(
    input_id_or_sentence: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str] = [],
    resolved: bool = True,
    search_type: str = "all"
) -> list[tuple[int, float]]:
    '''
    Bestimmt für einen einzelnen Input (ID oder Satz) die n ähnlichsten 
    Einträge aus dem definierten Suchraum (`space`).
    
    Die Methode behandelt jeden Untereintrag (Sublemma) der Anfrage-ID als
    eigenen Suchvektor. Die gefundenen Ergebnisse werden in einem mehrstufigen
    Verfahren zusammengeführt, das sowohl die Relevanz der Treffer als auch
    die Wichtigkeit und Vielfalt der anfragenden Untereinträge berücksichtigt.
    
    ### Parameter
    - input_id_or_sentence:
                    str
                    Ein einzelner String, der eine ID eines Regests (z.B. "10100001") ist.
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
    - list[tuple[int, float]]
                    Eine Liste von Tupeln `(ID, Ähnlichkeit)` für die Top-n-Treffer.
    '''
    try:
        int(input_id_or_sentence)
        return rte_id(input_id_or_sentence, model, model_name, n, space, resolved, search_type)
    except ValueError:
        return rte_sentence(input_id_or_sentence, model, model_name, n, space, resolved, search_type)     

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
    # # Überprüfen und Erstellen aller Indizes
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
    # VERGLEICHS_ID = '10700002'
    VERGLEICHS_ID = 'Achacius Chandorffer (Condorffer)  presb. Frising. dioc. de prov. de par. eccl. in Landaw Patav. dioc. de iure patron. Ludovici ducis Bavarie exist. (23 22 m. arg.) vacat. p. resign. Joachimi Pluemel c. reserv. ann. pens. 40 fl. adc. libr. monete 29 30 oct. 1455 S 485 271vs., L 503 87vss.'
    ANZAHL_TREFFER = 10
    # VERGLEICHS_INPUT = [str(i) for i in range(10100001, 10102998)]
    VERGLEICHS_INPUT = []

    for model_info in models_to_process:
        print(f"\n--- Starte Suche mit Modell: '{model_info['name']}' ---")
        
        try:
            start_zeit = time.time()
            
            # Lade das Modell für die Suche
            search_model = SentenceTransformer(model_info['id'])

            # Führe die Suche aus
            results = retrieve_top_examples(
                input_id_or_sentence=VERGLEICHS_ID, 
                model=search_model, 
                model_name=model_info['name'], 
                n=ANZAHL_TREFFER, 
                space=VERGLEICHS_INPUT, 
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
