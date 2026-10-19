'''
This modul enables searching for the vectors within a given vector
store, that are the most similar to the input sentence. It returns a
found IDs and their similarity scores
'''

from typing import Optional
from pathlib import Path
import numpy as np
import faiss
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import normalize
from .retrieve_top_examples import retrieve_top_n_ids
from .search_classes import SimilaritySearchResults
from .selection_logic import selection_logic
from .lemma_similarity_search import get_results
from .search_classes import QueryInfo

async def search_sentence(
    sentence: str,
    vs_path:str,
    n: int,
    search_space: list[str]|None = None,
    model_str: Optional[str] = None,
    lemma_structure: bool = False,
    return_lemma: bool = True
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
        lemma_structure (bool): Tells the code whether the data is in a lemma format
        return_lemma (bool): Only important if lemma_structure is true. Decides if lemmas or subentries are returned
    
    Returns:
        SimilaritySearchResults: Contains a list[tuple[str, float]], Each tuple contains a found lemma and its similarity score
    '''
    index_path = Path(vs_path)

    try:
        if lemma_structure:
            model_name, _ = vs_path.split("/")[-1].split("_")
        else:
            model_name = vs_path.split("/")[-1]
    except Exception as e:
        raise NameError(f"Invalid vectorstore name provided in path: Should conform to <model_name>") from e

    try:
        if model_str is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_str)
            model = AutoModel.from_pretrained(model_str)
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model_str or model_name}': {e}") from e

    # Load FAISS index
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index file not found: {index_path}\n"
            f"Please generate the index using the lemma_embedding script."
        )
    
    index = faiss.read_index(vs_path)
    all_ids_list = faiss.vector_to_array(index.id_map).tolist()
    all_ids_list = list(map(int, all_ids_list))

    # Consturcts the vectorstore from the search space
    if search_space is None:
        subset_ids = [sl_id for sl_id in all_ids_list]
    else:
        subset_ids = [sl_id for sl_id in all_ids_list if str(sl_id) in search_space]
    selector = faiss.IDSelectorArray(np.array(subset_ids, dtype=np.int64))
    
    
    
    encoded_input = tokenizer(
        sentence,
        padding=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.no_grad():
        model_output = model(**encoded_input)
        token_vectors = model_output["last_hidden_state"]
    
    new_index = index
    
    # Embeds sentence and adds it to a copy of the vectorstore
    vector = torch.mean(token_vectors, dim=1)
    vector = vector.detach().cpu().numpy()
    vector = normalize(vector, axis=1, norm='l2').astype("float32")
    vector_id = 1 + max(all_ids_list)
    new_index.add_with_ids(vector, np.array([vector_id], dtype='int64'))
    all_ids_list.append(vector_id)
    vector_id_str = str(vector_id)

    # Retrieves top n similar Ids to sentence
    results_per_query = retrieve_top_n_ids([vector_id_str], new_index, n * 5, selector)

    if lemma_structure and return_lemma:
        # Selects the top n hits for the query lemma out of the
        # subentry results using selection_logic()
        query_info_list = [QueryInfo(vector_id, vector_id, len(sentence))]
        similarity_search_results = selection_logic(
            vector_id_str, query_info_list, results_per_query, n
        )
    elif lemma_structure:
        # Selects the top n hits found for the query lemma. Contains
        # each subentry max one time, with its highest score 
        similarity_search_results = get_results(
            results_per_query, vector_id_str, n
        )
    else:
        # Selects the top n hits for the query lemma out of the
        # subentry results by sorting them by their scores
        similarity_search_results = SimilaritySearchResults(vector_id_str)
        for result in results_per_query:
            similarity_search_results.append(result)
        similarity_search_results.sort_self(n)
        

    return similarity_search_results

if __name__ == "__main__":
    pass
    # Sample Usage for the sentence similarity search function
    # INPUT_SENTENCE = 'Jacobus Holk consul civitas Lubic. cum uxore de locis interdictis 20 februarius 1413 L 160 211v.'
    # INDEX_PATH = 'sentence_store'
    # HITS = 5
    # try:
    #     start = time.time()
    #     MODEL = SentenceTransformer("all-mpnet-base-v2")
    #     results = search_sentence(INPUT_SENTENCE, "all-mpnet-base-v2", HITS, MODEL).get_result()
    #     end = time.time()
    #     duration = end - start
    #     print(f"Top {HITS} similar sentences to sentence '{INPUT_SENTENCE[:30]}...':")
    #     for hit in results:
    #         print(f"Sentence-ID: {hit[0]} | Similarity {hit[1]}")
    #     print(f"-> Loaded embedding model and found similar sentences in {duration:2f} seconds.")
    # except Exception as e:
    #     print(f" !! Error in the lemma_search: {e}")
