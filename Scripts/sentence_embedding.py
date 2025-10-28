'''
This module provides embedding functionalities
'''

import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import numpy as np
import faiss

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def embed_data(
    data: list[str],
    model: SentenceTransformer,
    index_path: Path
):
    '''
    text
    '''
    if index_path.exists():
        index = faiss.read_index(str(index_path))
        print(f'Index already exists at {str(index_path)}. The new data will be attached.')
    else:
        d = len(model.encode("I'm a test."))
        index = faiss.IndexFlatIP(d)
        index = faiss.IndexIDMap(index)
    

    all_ids_list = faiss.vector_to_array(index.id_map)
    all_ids_list = list(map(int, all_ids_list))
    len_data = len(data)
    if all_ids_list == []:
        i = 0
    else:
        i = max(all_ids_list) + 1
    for key in range(len_data):
        vector = model.encode(data[key])
        vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
        ids = np.array([int(key + i)], dtype=np.int64)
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
    TEXT_LIST = ["I have a car", "I love sunshine", "Tommorow I will be going to the swimming pool", "You are cooking",]
    INDEX_PATH = PROJECT_ROOT / 'sentence_store'
    embed_data(TEXT_LIST, SentenceTransformer('all-mpnet-base-v2'), INDEX_PATH)
