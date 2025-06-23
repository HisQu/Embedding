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
    if not os.path.exists('./RG_embedded'):
        os.makedirs('./RG_embedded')

    if resolved is True:
        res = 'resolved'
    else: res = 'unresolved'

    if os.path.exists(f'./RG_embedded/{model_name}_{res}'):
        index = faiss.read_index(f'./RG_embedded/{model_name}_{res}')
    else:
        d = len(model.encode('Ich bin ein Test'))
        index = faiss.IndexFlatIP(d)
        index = faiss.IndexIDMap(index)

    all_ids = faiss.vector_to_array(index.id_map)

    if resolved is True:
        needs_resolving = True

        # Check the first file in the list to see if resolving is already done
        first_file_path = f"./RG_data/rg_json/rg{rg_list[0]}.json"
        with open(first_file_path, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)

        first_entry_key = list(sample_data.keys())[0]

        # Check if the 'resolved_text' key exists in the header
        if 'resolved_text' in sample_data[first_entry_key]['header']:
            needs_resolving = False
        else:
            print("--> 'resolved_text' key not found. Running abbreviation resolving script.")

        if needs_resolving:
            print("--> Executing: python ../RG_data/scripts/resolving_abbreviations_json.py")
            os.system('python ../RG_data/scripts/resolving_abbreviations_json.py')

        text = 'resolved_text'
    else: 
        text = 'text'

    # Setup for chunking and progress bar
    total_rg_files = len(rg_list)
    print(f"Starting embedding for {total_rg_files} files.")

    for i, n in enumerate(rg_list):
        with open("".join([
            './RG_data/rg_json/rg', str(n), '.json']), 
                  'r', encoding='utf-8') as json_file:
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

def get_small_vector_store(id_list: Union[str, list[str]], path: str):
    
    if not os.path.exists(f'./RG_embedded/{path}'):
        raise FileNotFoundError(f"Path './RG_embedded/{path}' does not exist.")
    index = faiss.read_index(f'./RG_embedded/{path}')
    
    index = faiss.IndexFlatIP(index)
    
    new_index = faiss.IndexFlatIP(index.d)
    new_index = faiss.IndexIDMap(new_index)
    all_ids = faiss.vector_to_array(index.id_map).reshape(-1)

    if type(id_list) == str:
        id_list = [id_list]
    
    all_ids = faiss.vector_to_array(index.id_map).reshape(-1)
    
    for pos, id_val in enumerate(all_ids):
        str_id = str(id_val)[:-3]
        for j in id_list:
            if str_id == j:
                vector = index.reconstruct(pos).reshape(1, -1)
                new_index.add_with_ids(vector, np.array([id_val], dtype=np.int64))
    
    return new_index
    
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
    top_examples = []
    for i in input:
        top_examples.append(retrieve_top_examples(
            i, model, model_name, n, space, resolved, search_type))
    return top_examples

def retrieve_top_examples(
    input: str,
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[str],
    resolved: bool = True,
    search_type: str = "all"
) -> int:
    '''
    Bestimmt für jedes der Inputs die n ähnlichsten Sätze aus dem
    Suchraum
    
    Die Ähnlichkeiten der Treffer werden mithilfe cosine_similarity
    bestimmt und als Zahl zwischen 0 und 1 dargestellt.
    Je höher die Zahl, desto höher die Ähnlichkeit.
    
    ### Parameter
    - input         
        - list[str]
            Liste der einzubettenden Beispielsätze
        - list[int]
            Liste der einzubettenden IDs als RG Adressen
    - model:        SentenceTransformer
                    Das zu verwendende Embeddingmodell
    - model_name:    str
                    Das zu verwendende Embedding Model.
    - n:            int
                    Anzahl der angezeigten Treffer
    - resolved:     bool
                    Falls True, wird die Version der Regesten mit
                    aufgelösten Abkürzungen verwendet
    - space:        list[int]
                    Liste der Nummern der Regesten die durchsucht werden
                    sollen. Umfasst, wenn nicht anders angegeben, alle
                    Regesten.
    - search_type   str
        - 'all': Es werden zusammengesetzte Header + Lemmas durchsucht
        - 'header': Es wird nur nach ähnlichen Headern gesucht (Noch nicht verfügbar)
        - 'lemma: Suche nach ähnlichen Lemmas (Noch nicht verfügbar)
                    

    ### Rückgabe
    Ein int
    '''
    if resolved is True:
        res = 'resolved'
    else: res = 'unresolved'
    
    path = f'{model_name}_{res}'

    if not os.path.exists(f'./RG_embedded/{path}'):
        rg_list = get_rg_list(space)
        embed_regest(rg_list, model, model_name, resolved)
    
    index_input = get_small_vector_store(input, path)
    index_space = get_small_vector_store(space, path)
    top_examples = index_space.search(index_input, path)
    return top_examples[:n]


# sample usage
# embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')

if __name__ == "__main__":
    embed_regest([3], SentenceTransformer("all-mpnet-base-v2"), 'all-mpnet', False)
    # embed_entries(["10302168"], SentenceTransformer("all-mpnet-base-v2"), 'all-mpnet', False)
    # embed_regest([i for i in range(1, 11)], SentenceTransformer("all-mpnet-base-v2"), 'all-mpnet', True)
    # embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')
    print(retrieve_top_examples('10100001', SentenceTransformer("all-mpnet-base-v2"), 'all-mpnet', 10, [f'{i}' for i in range(10300001, 10302298)], False))
