import asyncio
import os
import sys
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError

sys.path.append(str(Path(__file__).parent.parent))

from embedding.lemma_embedding import embed_regest
from embedding.lemma_similarity_search import lemma_search
from embedding.search_classes import SimilaritySearchResults

def to_list_from_subentries(subentries: dict) -> list:
    if not isinstance(subentries, dict):
        return []
    def sort_key(k):
        try:
            return (0, int(k))
        except Exception:
            return (1, str(k))
    texts = []
    for k in sorted(subentries.keys(), key=sort_key):
        entry = subentries[k]
        if isinstance(entry, dict):
            t = entry.get("text")
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
        elif isinstance(entry, str) and entry.strip():
            texts.append(entry.strip())
    return texts

def transform_record(src_id: str, payload: dict) -> dict:
    header_text = ""
    if isinstance(payload, dict):
        header = payload.get("header")
        if isinstance(header, dict):
            header_text = (header.get("text") or "").strip()
        elif isinstance(header, str):
            header_text = header.strip()

        subentries = payload.get("subentries", {})
        sub_list = to_list_from_subentries(subentries)
    else:
        header_text = ""
        sub_list = []

    return {
        "id": str(src_id),
        "header": header_text,
        "subentries": sub_list,
    }

def load_and_modify_data(json_file: str) -> dict:
    """Load first entries from rg3.json and add one similar entry"""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    limited_data = dict(list(data.items())[:100])
    
    # Add one very similar entry to 10300001 for testing
    limited_data["10302999"] = {
        "header": {
            "text": "Johannes ep. Maguntinus"
        },
        "subentries": {
            "1": {
                "text": "m. prov. super vic. par. eccl. in Aulon August. dioc. perm. facta cum Johanne B., genitore suo, de par. eccl. in Bamberg August. dioc. cum disp. necessariis; uxor predicti Johannis, tunc cler. coniugati et in minore ord. constit., fuit Maria 10 dec. 1409 L 138 248."
            }
        }
    }
    
    return limited_data

def insert_data(data: dict, mongo_uri: str, db_name: str, coll_name: str):
    client = MongoClient(mongo_uri)
    col = client[db_name][coll_name]
    col.create_index("id", unique=True)

    ops = []
    for src_id, payload in data.items():
        doc = transform_record(src_id, payload if isinstance(payload, dict) else {})
        ops.append(UpdateOne({"id": doc["id"]}, {"$set": doc}, upsert=True))

    if not ops:
        print("No documents to import")
        return

    try:
        result = col.bulk_write(ops, ordered=False)
        print(f"Imported {len(data)} regests. Upserts: {result.upserted_count}, Updated: {result.modified_count}")
    except BulkWriteError as bwe:
        raise Exception(f"BulkWriteError: {bwe.details}")

def cleanup_database(mongo_uri: str, db_name: str):
    """Drop the test database"""
    try:
        client = MongoClient(mongo_uri)
        client.drop_database(db_name)
        print(f"Dropped database: {db_name}")
    except Exception as e:
        print(f"Error dropping database: {e}")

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
    json_file = Path(__file__).parent / "rg3.json"
    mongo_uri = "mongodb://localhost:27017"
    db_name = "UserData"
    collection_name = "RG_raw"
    model_name = "all-mpnet-base-v2"
    
    # Set environment variables for test database
    os.environ["MONGO_DB"] = db_name
    os.environ["RG_RAW_COLLECTION"] = collection_name
    
    # Calculate paths
    # embedding_dir = Path(__file__).parent.parent / "RG_embedded"
    # index_path = embedding_dir / f"{model_name}_resolved"
    index_path = "src/RG_embedded"
    
    try:
        print("Loading first entries from rg3.json and adding similar entry...")
        test_data = load_and_modify_data(json_file)
        insert_data(test_data, mongo_uri, db_name, collection_name)
        print("Data insertion completed")
        
        print("\nCreating embeddings...")
        model = SentenceTransformer('all-mpnet-base-v2')
        await embed_regest(index_path, model, model_name, resolved=True)
        print("Embedding creation completed")
        
        print("\nPerforming similarity search...")
        index_path = f"src/RG_embedded/{model_name}_resolved"
        test_id = "10300001"
        results_obj = await lemma_search(
            input_id=test_id,
            n=10,
            vs_path=index_path
        )
        results = results_obj.get_result()
        
        print(f"\nTop 10 similar regests to {test_id} (Achacius Berolczhaimer):")
        print("-" * 70)
        
        if results:
            for i, (regest_id, score) in enumerate(results, 1):
                print(f"{i:2d}. ID: {regest_id} | Score: {score:.4f}")
        else:
            print("No results found!")
            
        print("\nTest workflow completed successfully!")
        
    except Exception as e:
        print(f"Error in test workflow: {e}")
        
    finally:
        print("\nCleaning up...")
        cleanup_database(mongo_uri, db_name)
        cleanup_vectorstore(Path(index_path))
        print("Cleanup completed")

if __name__ == "__main__":
    asyncio.run(test_workflow())