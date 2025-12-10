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
    model_str: Optional[str] = None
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
            # model = SentenceTransformer(model_name)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
        else:
            # model = SentenceTransformer(model_str)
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
    len_data = len(sentences)

    # If vectorstore is empty, all ids will be given an id that is
    # equal to their position in the data, else their position is
    # max(all_ids_list) + their position in the data
    if all_ids_list == []:
        i = 0
    else:
        i = max(all_ids_list) + 1
    for key in range(len_data):
        # vector = model.encode(sentences[key])
        # vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
        encoded_input = tokenizer(sentences[key], return_tensors="pt")
        with torch.no_grad():
            model_output = model(**encoded_input)
            token_vectors = model_output["last_hidden_state"]
        
        vector = torch.mean(token_vectors, dim=1)
        vector = vector.detach().cpu().numpy()
        vector = normalize(
            np.array(vector).reshape(1, -1), axis=1, norm='l2'
        ).astype('float32')
        ids = np.array([int(key + i)], dtype=np.int64)
        # Adds each embedded input with a manually given id
        index.add_with_ids(vector, ids)
        progress = (key + 1) / len_data
        bar_length = 50
        filled_length = int(bar_length * progress)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        
        # Updated text shows file progress AND key progress
        progress_text = f'|{bar}| {progress:.1%} ({key + 1}/{len_data} keys)'
        print(progress_text, end='\r')
        sys.stdout.flush()
    
    faiss.write_index(index, str(index_path))
    print('File embedded', end='\r')
    sys.stdout.flush()
    print()

if __name__ == "__main__":
    # Sample usage
    TEXT_LIST = ["I have a car", "I love sunshine", "Tomorrow I will be going to the swimming pool", "You are cooking"]
    embed_sentence(TEXT_LIST, SentenceTransformer('all-mpnet-base-v2'), 'src/vectorstores/all-mpnet-base-v2')