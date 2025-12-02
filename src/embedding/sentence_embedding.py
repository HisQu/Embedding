'''
This module provides embedding functionalities for texts or similar
data structures.
Splitting the data in chunks should happen upstream as the ideal
splitting method is highly dependend on the data.
'''

import sys
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from dotenv import load_dotenv
import numpy as np
import faiss

def embed_sentence(
    sentences: list[str],
    model: SentenceTransformer,
    vs_path: str
):
    '''
    Embeds the data using the model and stores the embeddings in a
    faiss vector store at the given path.
    If a vectorstore already exists at index_path, the data will be
    appended to it.
    
    :args:
    - data (list[str]): Each string will be embedded and added to the
    store
    - model (SentenceTransformer): Will be used to embed the data
    - index_path (Path): Vectorstore will be generated at this position
    '''
    index_path = Path(vs_path)
    try:
        index_path.parent.mkdir(exist_ok=True, parents=True)
    except Exception as e:
        raise ValueError(f"Invalid vector store path provided: {vs_path}")
    
    if index_path.exists():
        index = faiss.read_index(str(vs_path))
        print(f'Index already exists at {str(vs_path)}. The new data will be attached.')
    else:
        d = len(model.encode("I'm a test."))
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
        vector = model.encode(sentences[key])
        vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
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