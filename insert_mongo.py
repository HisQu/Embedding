#!/usr/bin/env python3
import json
import sys
from pathlib import Path
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError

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
        "resolved_header": header_text,
        "resolved_subentries": sub_list,
    }

def main(json_path: str, mongo_uri: str = "mongodb://localhost:27017", db_name: str = "UserData", coll_name: str = "RG_raw", limit: int = 100):
    p = Path(json_path)
    if not p.exists():
        print(f"Datei nicht gefunden: {p}", file=sys.stderr)
        sys.exit(1)

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        print("Top-Level der JSON muss ein Objekt sein: {\"<id>\": {...}, ...}", file=sys.stderr)
        sys.exit(1)

    client = MongoClient(mongo_uri)
    col = client[db_name][coll_name]
    col.create_index("id", unique=True)

    # nur die ersten `limit` Einträge nehmen
    limited_items = list(data.items())[:limit]

    ops = []
    for src_id, payload in limited_items:
        doc = transform_record(src_id, payload if isinstance(payload, dict) else {})
        ops.append(UpdateOne({"id": doc["id"]}, {"$set": doc}, upsert=True))

    if not ops:
        print("Keine Dokumente zum Import gefunden.")
        return

    try:
        result = col.bulk_write(ops, ordered=False)
        print(f"Importiert {len(limited_items)} Regesten. Upserts: {result.upserted_count}, Aktualisiert: {result.modified_count}")
    except BulkWriteError as bwe:
        print("BulkWriteError:", bwe.details, file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Aufruf: python import_rg_raw.py <pfad_zur_jsondatei> [mongo_uri] [db] [collection] [limit]")
        sys.exit(1)
    json_path = sys.argv[1]
    mongo_uri = sys.argv[2] if len(sys.argv) > 2 else "mongodb://localhost:27017"
    db_name = sys.argv[3] if len(sys.argv) > 3 else "UserData"
    coll_name = sys.argv[4] if len(sys.argv) > 4 else "RG_raw"
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    main(json_path, mongo_uri, db_name, coll_name, limit)
