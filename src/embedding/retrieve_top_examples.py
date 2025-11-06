'''
This modul provides the retrieve_top_n_ids() function, which takes a
search vector and a vector store and returns the ids of the top n most
similar vectors from the vector store to the search vector
'''

import numpy as np
from .search_classes import Results, Hit
import faiss

def retrieve_top_n_ids(
    list_input_ids: list[str],
    index: faiss.IndexIDMap,
    n: int,
    selector: faiss.IDSelectorArray
) -> list[Results]:
    '''
    Retrieve_top_n performs an index.search on the given index and
    returns the n most similar vectors to the search_vector.
    '''
    all_ids_list: list[float] = faiss.vector_to_array(index.id_map).tolist()
    id_to_pos = {int(id_val): i for i, id_val in enumerate(all_ids_list)}

    for id_ in list_input_ids:
        if float(id_) not in all_ids_list:
            raise ValueError(
                f'ID {id_} is not in the vector store.')

    positions = [id_to_pos.get(int(id_)) for id_ in list_input_ids]
    inner_index = index.index
    search_vectors = np.array([inner_index.reconstruct(pos) for pos in positions])
    params = faiss.SearchParametersIVF()
    params.sel = selector
    distances, ids = index.search(search_vectors, k=n, params=params)

    results_per_query: list[Results] = []
    for i, id_ in enumerate(list_input_ids):
        results_per_query.append(Results(id_))
        for j, neighbor_id in enumerate(ids[i]):
            # Filtering out hits that are part of our inquiry 
            if neighbor_id != -1 and str(neighbor_id) not in list_input_ids:
                results_per_query[i].add_result(Hit(str(neighbor_id), float(distances[i][j])))
    return results_per_query
