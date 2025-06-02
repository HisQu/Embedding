import json
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def clean_text(text):
    text = text.replace('\n', ' ')
    text = re.sub(r'BOOK\s\d+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_into_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s for s in sentences if s]

def convert__to_json_with_embedding(input_txt_path: str, output_json_path: str, model: SentenceTransformer):
    with open(input_txt_path, 'r', encoding='utf-8') as file:
        raw_text = file.read()
    sentences = split_into_sentences(clean_text(raw_text))
    sentence_data = [{"text": sentence, "index": n, "embedding": model.encode(sentence).tolist()} for n, sentence in enumerate(sentences)]
    with open(output_json_path, 'w', encoding='utf-8') as json_file:
        json.dump(sentence_data, json_file, ensure_ascii=False, indent=2)

# Load annotated examples with precomputed embeddings
def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# Compute similarity and retrieve top examples
def retrieve_top_examples(input_text, examples, model, top_n=10):
    input_embedding = model.encode(input_text)
    input_embedding = np.array(input_embedding).reshape(1, -1)
    similarities = [(example, cosine_similarity(input_embedding, np.array(example['embedding']).reshape(1, -1))[0][0]) for example in examples]
    # similarities = [(example, cosine_similarity([input_embedding], [example['embedding']])[0][0]) for example in examples]
    sorted_examples = sorted(similarities, key=lambda x: x[1], reverse=True)
    return [example[0] for example in sorted_examples[:top_n]]

# Main function to retrieve top examples
def get_rag_context(input_text, annotated_examples_path, model):
    examples = load_json(annotated_examples_path)
    return retrieve_top_examples(input_text, examples, model)

if __name__ == "__main__":
    model = SentenceTransformer('all-mpnet-base-v2')
    model = model.to('cuda')
    convert__to_json_with_embedding('./performance_indicator/odyssey_en.txt', './performance_indicator/odyssey_en_embed.json', model)
    convert__to_json_with_embedding('./performance_indicator/odyssey_lat.txt', './performance_indicator/odyssey_lat_embed.json', model)
    
    sentences = load_json('./performance_indicator/sentences.json')

    points_strict = 0
    points_light = 0
    
    for i in range(0, 16):
        top_examples = get_rag_context(sentences[str(i)]['Englisch'], './performance_indicator/odyssey_en_embed.json', model)
        indz_lat = []
        for ex in top_examples:
            indz_lat += [ex['index']]
        top_examples = get_rag_context(sentences[str(i)]['Latein'], './performance_indicator/odyssey_lat_embed.json', model)
        indz_en = []
        for ex in top_examples:
            indz_en += [ex['index']]
        for i in indz_lat:
            for j in indz_en:
                if i - (i // 10) - 50 <= j and j <= i - (i // 10) + 50:
                    points_light += 1
                    if i - (i // 10) - 10 <= j and j <= i - (i // 10) + 10:
                        points_strict += 1
    
    print(points_strict, '/ 170 (schwere Bewertung)\n', points_light, '/ 170 (leichte Bewertung)')