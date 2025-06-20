import faiss
import numpy as np
from sklearn.preprocessing import normalize
import pickle

def save_vectors_with_texts(vectors, texts, index_filename, meta_filename):
    d = vectors.shape[1]
    # Vektoren normalisieren (für Cosine Similarity)
    vectors_normalized = normalize(vectors, axis=1, norm='l2').astype('float32')

    # Index erstellen: IndexFlatIP + IndexIDMap für IDs
    index = faiss.IndexIDMap(faiss.IndexFlatIP(d))

    # IDs vergeben (z.B. ab 1000)
    ids = np.array([i for i in range(len(texts))])

    # Vektoren mit IDs hinzufügen
    index.add_with_ids(vectors_normalized, ids)

    # Index speichern
    faiss.write_index(index, index_filename)

    # Texte mit IDs speichern (dict: id -> text)
    id_to_text = {idx: text for idx, text in zip(ids, texts)}
    with open(meta_filename, 'wb') as f:
        pickle.dump(id_to_text, f)

def load_index_and_search(index_filename, meta_filename, query_vectors, k=3):
    # Index laden
    index = faiss.read_index(index_filename)

    # Texte laden
    with open(meta_filename, 'rb') as f:
        id_to_text = pickle.load(f)

    # Query-Vektoren normalisieren
    query_vectors_normalized = normalize(query_vectors, axis=1, norm='l2').astype('float32')

    # Suche durchführen
    distances, indices = index.search(query_vectors_normalized, k)

    # Gefundene Texte zu den Indizes holen
    results = []
    for idx_list, dist_list in zip(indices, distances):
        hits = []
        for idx, dist in zip(idx_list, dist_list):
            text = id_to_text.get(idx, None)
            hits.append((idx, text, dist))
        results.append(hits)

    return results

# Beispiel-Nutzung:

d = 128
nb = 4
np.random.seed(123)
xb = np.random.random((nb, d)).astype('float32')
texts = ['a', 'b', 'c', 'd']

index_file = 'faiss_index.index'
meta_file = 'faiss_index.pkl'

# speichern
save_vectors_with_texts(xb, texts, index_file, meta_file)

# query vorbereiten
xq = np.random.random((5, d)).astype('float32')

# laden & suchen
results = load_index_and_search(index_file, meta_file, xq, k=3)

for i, hits in enumerate(results):
    print(f"Query {i}:")
    for idx, text, score in hits:
        print(f"  ID: {idx}, Text: {text}, Score: {score:.4f}")