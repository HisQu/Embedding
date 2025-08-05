'''
Evaluiert Embeddingmodelle danach wie schnell sie arbeiten und wie gut
die Treffer die sie finden sind.
'''
import random
import time
import embed
from sentence_transformers import SentenceTransformer
import pandas as pd

def embed_eval(models: list[dict[str, str]], n: int, search_space=[]):
    '''
    Evaluiert Embedding Modelle nach der Suchzeit und der
    Trefferähnlichkeit auf Latein.
    Hierfür werden zufällige keys generiert für die die 
    Durchschnittsähnlichkeit der n ähnlichsten Vektoren bestimmt wird.

    Eingabe:
    - Liste der zu testenden Embedding Modelle
    - Liste der Regesten anhand derer getestet werden soll als list[int]
    
    Ausgabe:
    Pandas Datenstruktur in der die Ergebnisse sortiert nach Ähnlichkeit
    aufgeführt sind
    '''
    df = pd.DataFrame({
        'Modelname': pd.Series(dtype='str'),
        'Durchschnitt Latein': pd.Series(dtype='float'),
        'Rechenzeit': pd.Series(dtype='float')})

    key_list = [str(random.randint(10300001, 10302298)) for _ in range(0, 10)]

    for model_info in models:
        model_name = model_info['name']
        print(f"\n--- Starte Suche mit Modell: '{model_name}' ---")

        try:
            results = []

            # Lade das Modell für die Suche
            search_model = SentenceTransformer(model_info['id'])

            # Führe die Suche aus
            start_zeit = time.time()
            for key in key_list:
                results += [embed.retrieve_top_examples(
                    key, search_model,model_name, n, search_space)[0][1]]
            end_zeit = time.time()
            average = sum(results) / len(results)
            dauer = end_zeit - start_zeit
            df.loc[len(df)] = [model_name, average, dauer]

        except Exception as e:
            print(f"!! Fehler bei der Beispielsuche mit Modell {model_info['id']}: {e}")
    df = df.sort_values(by='Durchschnitt Latein', ascending=False).reset_index(drop=True)
    return df

if __name__ == "__main__":
    # Definition der Modelle, für die Embeddings erstellt werden sollen
    models_to_process = [
        {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
        {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name':
            'paraphrase-multilingual'},
        {'id': 'sentence-transformers/LaBSE', 'name': 'LaBSE'},
        {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name':
            'paraphrase-multilingual-mpnet'},
        {'id': 'intfloat/multilingual-e5-large', 'name': 'multilingual-e5-large'},
        {'id': 'silencesys/paraphrase-xlm-r-multilingual-v1-fine-tuned-for-latin', 'name':
            'paraphrase-multilingual-for-latin'},
        {'id': 'thenlper/gte-large', 'name': 'gte-large'}
	]
    search_space = [str(i) for i in range(10100001, 10302298)]
    # search_space =[]
    df = embed_eval(models_to_process, 5, search_space)
    print(df)
