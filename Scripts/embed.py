'''
Dieses Modul stellt Embedding Operationen zur Verfügung 
'''

import json
import re
from typing import Union
import sys
from embedding_classes import RegestObject, SemanticSimilarity
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import numpy as np
import faiss
import os

def padding(i: int) -> str:
    if i < 10: return str('0' + str(i))
    return str(i)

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
        index = faiss.IndexIDMap(faiss.IndexFlatIP(d))
    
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
        if int(str(rg_keys[0]) + '00') not in all_ids:
            total_keys_in_file = len(rg_keys)
            for j, key in enumerate(rg_keys):
                vector = model.encode(rg_data[key]['header'][text])
                vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                index.add_with_ids(vector, int(key + '00'))
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
                else: key_subentries = []
                for k, subentry in enumerate(key_subentries):
                    vector = model.encode(str(rg_data[key]['header'][text] + rg_data[key]["subentries"][subentry][text]))

                    vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                    index.add_with_ids(vector, int(key + padding(k)))

                progress = (j + 1) / total_keys_in_file
                bar_length = 50
                filled_length = int(bar_length * progress)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)

                # Updated text shows file progress AND key progress
                progress_text = f'File {i + 1}/{total_rg_files} (rg{n}.json): |{bar}| {progress:.1%} ({j + 1}/{total_keys_in_file} keys)'
                print(progress_text, end='\r')
                sys.stdout.flush()
            
            faiss.write_index(index, f'./RG_embedded/{model_name}_{res}')
            print()

        else:
            print(f"File {i + 1}/{total_rg_files} (rg{n}.json): Already embedded. Skipping.")

def embed_entries(input: Union[list[str], list[int]], model: SentenceTransformer) -> faiss.IndexIDMap:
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
    d = len(model.encode('Ich bin ein Test'))
    index = faiss.IndexIDMap(faiss.IndexFlatIP(d))
    if type(input) == list[str]:
        for i, sentence in enumerate(input):
            vector = model.encode(sentence)
            vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
            index.add_with_ids(vector, i)
    else:
        pass

    return index

def get_vectors_search_space(space: list[int], index: faiss.IndexIDMap):
    '''
    Gibt ein Faiss Objekt zurück, dass nur den gewünschten Suchraum enthält
    '''
    new_index = faiss.IndexIDMap(faiss.IndexFlatIP(index.d))
    
    all_ids = faiss.vector_to_array(index.id_map)
    
    for i in range(index.ntotal):
        vector_id = all_ids[i]
        if vector_id in space:
            vector = index.reconstruct(i).reshape(1, -1)  # (1, d)
            new_index.add_with_ids(vector, np.array([vector_id], dtype=np.int64))
    
    return new_index

def retrieve_top_examples_list(
    input: Union[list[str], list[int]],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    resolved: bool,
    space: list[int],
    search_type: str = "all"
):
    top_examples = []
    for i in input:
        top_examples.append(retrieve_top_examples(i, model, model_name, n, resolved, space, search_type))
    return top_examples

def retrieve_top_examples(
    input: Union[str, int],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    space: list[int],
    resolved: bool = True,
    search_type: str = "all"
) -> list[int]:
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
        - 'header': Es wird nur nach ähnlichen Headern gesucht
        - 'lemma: Suche nach ähnlichen Lemmas (Noch nicht verfügbar)
                    

    ### Rückgabe
    Ein int
    '''
    if resolved is True:
        res = 'resolved'
    else: res = 'unresolved'

    index_reg = faiss.read_index(f'./RG_embedded/{model_name}_{res}')
    index_reg = get_vectors_search_space(space, index_reg)
    index_input = embed_entries(input, model)
    top_examples = index_reg.search(index_input, n)
    return top_examples[1]


# sample usage
# embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')

if __name__ == "__main__":
    embed_regest([i for i in range(1, 11)], SentenceTransformer("all-mpnet-base-v2"), 'all-mpnet', True)
    embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')
    print(retrieve_top_examples(10100001, SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini', 10, [i for i in range(10300001, 10302298)], False))