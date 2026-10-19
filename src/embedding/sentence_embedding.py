'''
This module provides embedding functionalities for texts or similar
data structures.
Splitting the data in chunks should happen upstream as the ideal
splitting method is highly dependend on the data.
'''

import sys
import os
from pathlib import Path
from typing import Optional
import numpy as np
import faiss
from .transformer_pooling import embed_texts, embedding_dimension, load_transformer

def embed_sentence(
    sentences: list[str],
    vs_path: str,
    model_str: Optional[str] = None,
    mean_pooling: bool = True
):
    '''
    Embeds the data using the model and stores the embeddings in a
    faiss vector store at the given path.
    If a vectorstore already exists at index_path, the data will be
    appended to it.
    
    Args: 
        sentences (list[str]): Each string will be embedded and added to the store
        vs_path (str): Path to the vectorstore, for example: "src/vectorstores/all-mpnet-base-v2"
        model_name (Optional[str]): Official name of the model, incase name in vs_path differs from huggingface model
        mean_pooling (bool): If True: mean pooling, else: max pooling
    Returns:
        None: Creates/updates FAISS index file
    '''
    index_path = Path(vs_path)
    try:
        index_path.parent.mkdir(exist_ok=True, parents=True)
    except Exception as e:
        raise ValueError(f"Invalid vector store path provided: {vs_path}")

    try:
        model_name = vs_path.split("/")[-1]
    except Exception as e:
        raise NameError(f"Invalid vectorstore name provided in path: Should conform to <model_name>") from e

    tokenizer, model = load_transformer(model_str or model_name)

    if index_path.exists():
        index = faiss.read_index(str(vs_path))
        print(f'Index already exists at {str(vs_path)}. The new data will be attached.')
    else:
        index = faiss.IndexFlatIP(embedding_dimension(model))
        index = faiss.IndexIDMap(index)
    
    # Contains all ids within the vectorstore
    all_ids_list= faiss.vector_to_array(index.id_map)
    all_ids_list = list(map(int, all_ids_list))

    # If vectorstore is empty, all ids will be given an id that is
    # equal to their position in the data, else their position is
    # max(all_ids_list) + their position in the data
    if all_ids_list == []:
        i = 0
    else:
        i = max(all_ids_list) + 1
    
    vectors = embed_texts(tokenizer, model, sentences, mean_pooling)
    ids = np.arange(i, i + vectors.shape[0], dtype=np.int64)
    # Adds each embedded input with a manually given id
    index.add_with_ids(vectors, ids)
    sys.stdout.flush()
    
    faiss.write_index(index, str(index_path))
    print('File embedded', end='\r')
    print()

if __name__ == "__main__":
    pass
    # # Sample usage
    # TEXT_LIST = ["I have a car", "I love sunshine", "Tomorrow I will be going to the swimming pool", "You are cooking"]
    # embed_sentence(TEXT_LIST, SentenceTransformer('all-mpnet-base-v2'), 'src/vectorstores/all-mpnet-base-v2')