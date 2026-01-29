'''
This module provides quality of life features for embedding regest
volumes. It is to use embed_rg() for embeding regests
'''
import sys
import os
from typing import Optional
from pathlib import Path
from typing import Any
import numpy as np
import torch
# from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import normalize
import faiss
from MongoDBAPI.RG_raw import get_regest_raw_by_regest_id, get_collection

from embedding.resolve_abbreviations import resolve_abbreviations_for_regest_list_mongodb

def padding(i: int, digit: int) -> str:
    '''
    Converts int i in a str with length digit
    '''
    n = 10
    while digit > 0:
        digit -= 1
        if i < n:
            return str('0' * digit + str(i))
        n *= 10
    return str(i)

# TODO: this should be a MongoDBAPI function
async def fetch_all_regests() -> list[dict[str, Any]]:
    '''
    Get all regests from MongoDB.
    
    Returns:
        List[Dict]: List of all regests
    '''
    collection = await get_collection(
        os.getenv("MONGO_DB", "UserData"), 
        os.getenv("RG_RAW_COLLECTION", "RG_raw")
    )
    # Get all regests
    cursor = collection.find({})
    regests = await cursor.to_list(length=None)
    return regests

async def ensure_abbreviations_resolved(regest_ids: list[str], resolved: bool) -> bool:
    '''
    Ensure that abbreviations are resolved for the given regests if needed.
    
    Args:
        regest_ids (List[str]): List of regest IDs to check
        resolved (bool): Whether resolved text is needed
        
    Returns:
        bool: True if all regests have resolved text (or if not needed)
    '''
    if not resolved:
        return True
    
    needs_resolving = False
    
    # Check first few to see if resolution is needed
    # This is a lazy fix, for the future the MongoDBAPI should have a method 
    # to check resolved_regests <= all_regests
    for regest_id in regest_ids[:3]:
        try:
            regest = await get_regest_raw_by_regest_id(regest_id)
            print(regest)
            if regest and not (hasattr(regest, 'resolved_header') and regest.resolved_header):
                needs_resolving = True
        except Exception as e:
            print(f"Warning: Could not check regest {regest_id}: {e}")
    
    if needs_resolving:
        print("Found regests needing abbreviation resolution, starting resolution...")
        
        # Process in smaller batches to avoid overwhelming the system
        batch_size = 50
        total_resolved = 0
        
        for i in range(0, len(regest_ids), batch_size):
            batch = regest_ids[i:i + batch_size]
            results = await resolve_abbreviations_for_regest_list_mongodb(batch)
            total_resolved += results.get('success', 0)
            
            if i % (batch_size * 5) == 0:  # Progress update every 5 batches
                print(f"    Resolved {total_resolved}/{len(regest_ids)} regests...")
        
        print(f"Abbreviation resolution completed for {total_resolved} regests")
    
    return True

def get_text_from_regest(regest_doc: dict[str, Any], resolved: bool) -> str:
    '''
    Extract the appropriate text from a MongoDB regest document.
    
    Args:
        regest_doc (Dict): The raw MongoDB document
        resolved (bool): Whether to use resolved text
        
    Returns:
        str: The combined header and subentries text
    '''
    if resolved:
        # Use resolved fields if available
        header_text = regest_doc.get('resolved_header', regest_doc.get('header', ''))
        subentries = regest_doc.get('resolved_subentries', regest_doc.get('subentries', []))
    else:
        # Use original fields
        header_text = regest_doc.get('header', '')
        subentries = regest_doc.get('subentries', [])
    
    # Combine header with all subentries
    full_text = header_text
    for subentry in subentries:
        full_text += " " + subentry
    
    return full_text.strip()

async def embed_lemma(vs_path: str, model_str: Optional[str] = None, mean_pooling: bool = True):
    '''
    Embeds all regests from MongoDB using the specified model.
    The provided path to the vector store should follow this naming
    convention: <model_name>_<(un)resolved>
    
    Args:
        vs_path (str): Path to the vectorstore, for example: "src/RG_embedded/sentence-transformer/all-mpnet-base-v2_resolved"
        model_name (Optional[str]): Official name of the model, incase name in vs_path differs from huggingface model
        mean_pooling (bool): If True: mean pooling, else: max pooling
    Returns:
        None: Creates/updates FAISS index file
    '''
    index_path = Path(vs_path)
    try:
        index_path.parent.mkdir(exist_ok=True, parents=True)
    except Exception as e:
        raise ValueError(f"Invalid vector store path provided: {vs_path}") from e

    try:
        model_name, res = vs_path.split("/")[-1].split('_')
        
    except Exception as e:
        raise NameError(f"Invalid vectorstore name provided in path: Should conform to <model_name>_<(un)resolved> convention") from e
    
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
    
    resolved = res == "resolved"

    if index_path.exists():
        index = faiss.read_index(str(index_path))
        print(f"Loaded existing index from {index_path}")
    else:
        # d = len(model.encode('Ich bin ein Test'))
        test_vector = 'Ich bin ein Test'
        encoded_input = tokenizer(test_vector, return_tensors="pt")
        out = model(**encoded_input)
        d = out["last_hidden_state"].shape[-1]
        index = faiss.IndexFlatIP(d)
        index = faiss.IndexIDMap(index)

    # all_ids contains all vector manually given ids in the index
    all_ids = faiss.vector_to_array(index.id_map)
    existing_ids = set(all_ids.tolist())

    
    print("--> Fetching all regests from MongoDB...")
    regests = await fetch_all_regests()
    print(f"Found {len(regests)} regests in database")

    # Ensure abbreviations are resolved if needed
    regest_ids = [regest_doc['id'] for regest_doc in regests]
    await ensure_abbreviations_resolved(regest_ids, resolved)

    # Filter out regests that are already embedded
    regests_to_embed = []
    for regest_doc in regests:
        regest_id = regest_doc['id']
        
        # Check if this regest (with main entry) is already embedded
        first_subentry_id = int(regest_id + '001')
        if first_subentry_id not in existing_ids:
            regests_to_embed.append(regest_doc)
    
    if not regests_to_embed:
        print("All regests are already embedded. Nothing to do.")
        return
    
    print(f"Embedding {len(regests_to_embed)} new regests...")
    
    # Process each regest
    embedded_count = 0
    total_regests = len(regests_to_embed)
    
    for i, regest_doc in enumerate(regests_to_embed):
        regest_id = regest_doc['id']
        
        try:
            # Get subentries count
            subentries = regest_doc.get('subentries', [])
            if resolved and 'resolved_subentries' in regest_doc:
                subentries = regest_doc['resolved_subentries']
            
            header_text = regest_doc.get('resolved_header' if resolved else 'header', '')
            
            for k, subentry_text in enumerate(subentries):
                if subentry_text.strip():
                    # Combine header with individual subentry
                    subentry_full_text = header_text + " " + subentry_text
                    
                    encoded_input = tokenizer(subentry_full_text, return_tensors="pt")
                    with torch.no_grad():
                        model_output = model(**encoded_input)
                        token_vectors = model_output["last_hidden_state"]
                    
                    if mean_pooling:
                        sub_vector = torch.mean(token_vectors, dim=1)
                    else:
                        sub_vector = torch.max(token_vectors, dim=1).values
                    sub_vector = sub_vector.detach().cpu().numpy()
                    sub_vector = normalize(
                        np.array(sub_vector).reshape(1, -1), axis=1, norm='l2'
                    ).astype('float32')
                    
                    # Subentry ID (e.g., 10300001001, 10300001002, etc.)
                    subentry_id = np.array([int(regest_id + padding(k + 1, 3))], dtype=np.int64)
                    index.add_with_ids(sub_vector, subentry_id)
                    embedded_count += 1
        
        except Exception as e:
            print(f"Error embedding regest {regest_id}: {e}")
            continue

        progress = (i + 1) / total_regests
        bar_length = 50
        filled_length = int(bar_length * progress)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        
        # Progress text shows current progress and embedded vectors count
        progress_text = f'MongoDB Embedding: |{bar}| {progress:.1%} ({i + 1}/{total_regests} regests) | Vectors: {embedded_count}'
        print(progress_text, end='\r')
        sys.stdout.flush()

    
    # Save the final index
    faiss.write_index(index, str(index_path))
    print()
    
    print(f"\nEmbedding completed.")
    print(f"   - Processed regests: {len(regests_to_embed)}")
    print(f"   - Embedded vectors: {embedded_count}")
    print(f"   - Index saved to: {index_path}")

# sample usage
# await embed_regest_mongodb(SentenceTransformer('all-mpnet-base-v2'), 'all-mpnet', True)

if __name__ == "__main__":
    import asyncio
    async def main():

        await embed_lemma("src/RG_embedded/'all-mpnet-base-v2'_resolved")

        # models_to_process = [
        #     {'id': 'all-mpnet-base-v2', 'name': 'all-mpnet'},
        #     {'id': 'paraphrase-multilingual-MiniLM-L12-v2', 'name': 'paraphrase-multilingual'},
        #     {'id': 'sentence-transformers/LaBSE', 'name': 'LaBSE'},
        #     {'id': 'paraphrase-multilingual-mpnet-base-v2', 'name': 'paraphrase-multilingual-mpnet'},
        #     {'id': 'intfloat/multilingual-e5-large', 'name': 'multilingual-e5-large'},
        #     {'id': 'silencesys/paraphrase-xlm-r-multilingual-v1-fine-tuned-for-latin', 'name': 'paraphrase-multilingual-for-latin'},
        #     {'id': 'thenlper/gte-large', 'name': 'gte-large'}
        # ]
        # print("===== ERSTELLE EMBEDDING-INDIZES =====")

        # for model_info in models_to_process:
        #     print(f"\n--- Verarbeite Modell: {model_info['name']} ---")
        #     try:
        #         start = time.time()
        #         model = SentenceTransformer(model_info['id'])
        #         embed_regest(
        #             model=model, 
        #             model_name=model_info['name'], 
        #             resolved=True
        #         )
        #         end = time.time()
        #         duration = end - start
        #         print(f"Embedded Regest-Data in {duration:2f} seconds.")
        #     except Exception as e:
        #         print(f"!! Fehler bei der Verarbeitung von Modell {model_info['id']}: {e}")

    asyncio.run(main())