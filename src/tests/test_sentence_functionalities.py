import asyncio
import os
import sys
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError

sys.path.append(str(Path(__file__).parent.parent))

from embedding.sentence_embedding import embed_sentence
from embedding.sentence_similarity_search import search_sentence

async def test_workflow():
    # Calculate paths
    INDEX_PATH = "src/vectorstores/all-mpnet-base-v2"
    
    try:
        print("\nCreating embeddings...")
        MODEL = SentenceTransformer('all-mpnet-base-v2')
        TEXT_LIST = [
            "I have a car",
            "I love sunshine",
            "Tomorrow I will be going to the swimming pool",
            "You are cooking"
        ]
        embed_sentence(TEXT_LIST, MODEL, INDEX_PATH)
        print("Embedding creation completed")
        
        print("\nPerforming similarity search...")
        INPUT_SENTENCE = 'Jacobus Holk consul civitas Lubic. cum uxore de locis interdictis 20 februarius 1413 L 160 211v.'
        HITS = 5
        results = search_sentence(INPUT_SENTENCE, INDEX_PATH, HITS, MODEL).get_result()
        if results != []:
            print(f"Top {HITS} similar sentences to sentence '{INPUT_SENTENCE[:30]}...':")
            for hit in results:
                print(f"Sentence-ID: {hit[0]} | Similarity {hit[1]}")
        else:
            print("No results found!")
            
        print("\nTest workflow completed successfully!")
        
    except Exception as e:
        print(f"Error in test workflow: {e}")

if __name__ == "__main__":
    asyncio.run(test_workflow())