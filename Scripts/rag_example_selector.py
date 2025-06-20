# Aus https://github.com/HisQu/NER/tree/main/scripts übernommen

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load annotated examples with precomputed embeddings
def load_annotated_examples_with_embeddings(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# Compute similarity and retrieve top examples
def retrieve_top_examples(input_text, examples, model, top_n=10):
    input_embedding = model.encode(input_text)
    similarities = [(example, cosine_similarity([input_embedding], [example['embedding']])[0][0]) for example in examples]
    sorted_examples = sorted(similarities, key=lambda x: x[1], reverse=True)
    return [example[0] for example in sorted_examples[:top_n]]

# Main function to retrieve top examples
def get_rag_context(input_text, annotated_examples_path, model):
    examples = load_annotated_examples_with_embeddings(annotated_examples_path)
    return retrieve_top_examples(input_text, examples, model)

if __name__ == "__main__":
    embedding_model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    embedding_model = embedding_model.to('cuda')  # Ensure GPU usage

    # Paths to the annotated examples with embeddings
    annotated_examples_path = '../output/rg_sample_with_embeddings.json'

    # Sample input for testing
    input_text = "Sample regesta text that needs entity extraction."

    # Retrieve top examples
    top_examples = get_rag_context(input_text, annotated_examples_path, embedding_model)
    print("Top Examples for Context:")
    for example in top_examples:
        print(f"Header: {example['header']}")
        print(f"Subentries: {example['subentries']}")
