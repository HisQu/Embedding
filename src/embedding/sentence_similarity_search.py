'''
This modul enables searching for the vectors within a given vector
store, that are the most similar to the input sentence. It returns a
found IDs and their similarity scores
'''

import time
from typing import Optional
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from .retrieve_top_examples import retrieve_top_n_ids
from .search_classes import SimilaritySearchResults

def search_sentence(
    sentence: str,
    vs_path:str,
    n: int,
    search_space: list[str]|None = None,
    model_str: Optional[str] = None
) -> SimilaritySearchResults:
    '''
    Searches for similar sentences from a vectorstore to an
    input sentence. 
    
    Args:
        sentence (str): Sentence for which to search for similar sentences
        vs_path (str): Path to the vectorstore, for example: "src/vectorstores/all-mpnet-base-v2"
        n (int): number of hits to return
        search_space (list[str]|None): Ids within the store that should be looked at
        model_name (Optional[str]): Official name of the model, incase name in vs_path differs from huggingface model
    
    Returns:
        SimilaritySearchResults: Contains a list[tuple[str, float]], Each tuple contains a found lemma and its similarity score
    '''
    index_path = Path(vs_path)

    try:
        model_name = vs_path.split("/")[-1]
    except Exception as e:
        raise NameError(f"Invalid vectorstore name provided in path: Should conform to <model_name>") from e

    if model_str is None:
        model = SentenceTransformer(model_name)
    else:
        model = SentenceTransformer(model_str)

    # Load FAISS index
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index file not found: {index_path}\n"
            f"Please generate the index using the lemma_embedding script."
        )
    index = faiss.read_index(vs_path)
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()

    # Consturcts the vectorstore from the search space
    if search_space is None:
        subset_ids = [sl_id for sl_id in all_ids_list]
    else:
        subset_ids = [sl_id for sl_id in all_ids_list if str(sl_id) in search_space]
    selector = faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))

    # Embeds sentence and adds it to a copy of the vectorstore
    vector = model.encode(sentence)
    vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
    new_index = index
    vector_id = 1 + max(all_ids_list)
    new_index.add_with_ids(vector, np.array([vector_id], dtype='int64'))
    # Retrieves top n similar Ids to sentence
    top_n_ids = retrieve_top_n_ids([str(vector_id)], new_index, n, selector)[0]
    return top_n_ids

if __name__ == "__main__":
    # Sample Usage for the sentence similarity search function
    INPUT_SENTENCE = 'Jacobus Holk consul civitas Lubic. cum uxore de locis interdictis 20 februarius 1413 L 160 211v.'
    INDEX_PATH = 'sentence_store'
    HITS = 5
    try:
        start = time.time()
        MODEL = SentenceTransformer("all-mpnet-base-v2")
        results = search_sentence(INPUT_SENTENCE, "all-mpnet-base-v2", HITS, MODEL).get_result()
        end = time.time()
        duration = end - start
        print(f"Top {HITS} similar sentences to sentence '{INPUT_SENTENCE[:30]}...':")
        for hit in results:
            print(f"Sentence-ID: {hit[0]} | Similarity {hit[1]}")
        print(f"-> Loaded embedding model and found similar sentences in {duration:2f} seconds.")
    except Exception as e:
        print(f" !! Error in the lemma_search: {e}")