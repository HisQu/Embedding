import asyncio
import os
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from embedding.sentence_embedding import embed_sentence
from embedding.sentence_similarity_search import search_sentence

def cleanup_vectorstore(index_path: Path):
    """Remove the vectorstore file"""
    try:
        if index_path.exists():
            index_path.unlink()
            print(f"Removed vectorstore: {index_path}")
    except Exception as e:
        print(f"Error removing vectorstore: {e}")

async def test_workflow():
    # Configuration
    model_name = "sentence-transformers/all-mpnet-base-v2"
    
    # Calculate paths
    index_path = f"src/vectorstores/{model_name}"
    
    try:
        sentences: list[str] = [
            "I have a car.",
            "I am loving the sunshine today.",
            "Tomorrow I will be going to the swimming pool.",
            "You are cooking."
        ]
        embed_sentence(sentences, index_path, model_name)
        print("Embedding creation completed")
        
        print("\nPerforming similarity search...")
        search_sent = 'The weather is great.'
        results_obj = await search_sentence(
            search_sent,
            index_path,
            3,
            None,
            model_name
        )
        results = results_obj.get_result()
        
        print(f"\nTop 3 similar regests to {search_sent}:")
        print("-" * 70)
        
        if results:
            for i, (regest_id, _, score) in enumerate(results, 1):
                print(f"{i:2d}. ID: {regest_id} | Score: {score:.4f}")
        else:
            print("No results found!")
            
        print("\nTest workflow completed successfully!")
        
    except Exception as e:
        print(f"Error in test workflow: {e}")
        
    finally:
        print("\nCleaning up...")
        cleanup_vectorstore(Path(index_path))
        print("Cleanup completed")

if __name__ == "__main__":
    asyncio.run(test_workflow())