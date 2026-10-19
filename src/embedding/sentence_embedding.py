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
# from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import normalize
import numpy as np
import faiss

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

    try:
        if model_str is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_str)
            model = AutoModel.from_pretrained(model_str)
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model_str or model_name}': {e}") from e

    if index_path.exists():
        index = faiss.read_index(str(vs_path))
        print(f'Index already exists at {str(vs_path)}. The new data will be attached.')
    else:
        # d = len(model.encode('Ich bin ein Test'))
        test_vector = 'Ich bin ein Test'
        encoded_input = tokenizer(test_vector, return_tensors="pt")
        out = model(**encoded_input)
        d = out["last_hidden_state"].shape[-1]
        index = faiss.IndexFlatIP(d)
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
    
    encoded_input = tokenizer(
        sentences,
        padding=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.no_grad():
        model_output = model(**encoded_input)
        token_vectors = model_output["last_hidden_state"]
    
    if mean_pooling:
        vectors = torch.mean(token_vectors, dim=1)
    else:
        vectors = torch.max(token_vectors, dim=1).values

    vectors = vectors.detach().cpu().numpy()
    vectors = normalize(vectors, axis=1, norm='l2').astype("float32")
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