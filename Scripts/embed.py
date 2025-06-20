'''
Dieses Modul stellt Embedding Operationen zur Verfügung 
'''

import json
import re
from typing import Union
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

    if os.path.exists(f'./RG_embedded/{model_name}'):
        index = faiss.read_index(f'./RG_embedded/{model_name}')
    else: 
        d = len(model.encode('Ich bin ein Test'))
        index = faiss.IndexIDMap(faiss.IndexFlatIP(d))
    
    all_ids = faiss.vector_to_array(index.id_map)

    if resolved is True:
        text = 'resolved_text'
    else: text = 'text'

    for n in rg_list:
        with open("".join([
            './RG_data/rg_json/rg', str(n), '.json']), 
                  'r', encoding='utf-8') as json_file:
            rg_data = json.load(json_file)

        rg_keys = list(rg_data.keys())
        if int(str(rg_keys[0]) + '00') not in all_ids:
            for key in rg_keys:
                vector = model.encode(rg_data[key]['header'][text])
                vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                index.add_with_ids(vector, int(key + '00'))
                if 'subentries' in rg_data[key]:
                    key_subentries = list(rg_data[key]['subentries'])
                else: key_subentries = []
                for i, subentry in enumerate(key_subentries):
                    vector = model.encode(str(rg_data[key]['header'][text] + rg_data[key]["subentries"][subentry][text]))
                    vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
                    index.add_with_ids(vector, int(key + padding(i)))

    faiss.write_index(index, f'./RG_embedded/{model_name}')

def embed_entries(input: Union[list[str], list[int]], model: str) -> list[RegestObject]:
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
    examples = []
    if type(input) == list[int]:
        for i in input:
            pass
    else: 
        for i, sent in enumerate(input):
            examples += RegestObject()


def retrieve_top_examples(
    input: Union[list[str], list[int]],
    model: SentenceTransformer,
    model_name: str,
    n: int,
    resolved: bool,
    space: list[int] = [i for i in range(1, 11)],
    search_type: str = "all"
) -> SemanticSimilarity:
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
    SemanticSimilarity Datenstruktur
    '''
    embed_regest(space, model, model_name)
    embed_entries(input, model)

    
    

# sample usage
# embed_regest([3], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini')

if __name__ == "__main__":
    embed_regest([i for i in range(3, 4)], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini', True)