'''
This module handles abbreviation resolution for regest volumes.
It processes and expands abbreviations in the Reportorium Germanicum data.

Importing it loads neither pandas nor MongoDBAPI: abk_finden() needs
pandas (embedding[build]) and the MongoDB functions need MongoDBAPI
(embedding[mongo]); both are imported where they are used.
'''
import json
import re
from pathlib import Path
from types import ModuleType
from importlib import import_module

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_META_DIR = DATA_DIR / "meta"


def _optional_module(name: str, extra: str) -> ModuleType:
    '''
    Imports a module of an optional extra, naming the extra if it is missing.
    '''
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name is None or name.split(".")[0] != error.name.split(".")[0]:
            raise
        raise RuntimeError(f"{name} is not installed; install embedding[{extra}]") from None

def abk_korrigieren(abk_list: list[tuple[str, str]]) -> list[tuple[str, str]]:
    '''
    Corrects abreviation resolutions
    '''
    new_abk_list = []
    for abk in abk_list:
        if '?' in abk[1]:
            if abk[1] != '?':
                new_abk_list += [(abk[0], "".join(abk[1].split('?')))]
        else:
            new_abk_list += [abk]
    return new_abk_list

def abk_finden():
    '''
    Creates a json file with definitv resolutions that are used whithin
    the regests. 
    
    Used files:
    ./data/meta/RGAbkVerz.xls
    ./data/meta/Dioc-Abkuerzungen.txt
    
    The resolutions are sorted by length, so that longer abbreviations
    as 'o. fr. herem. s. Aug.' get resolved, to avoid parts of it being
    resolved leading the longer version not being recognized.
    
    Schemme of the json file ./src/data/meta/eindeutigeAbk.json:
    {int: {'Abkuerzung': str, 'Ausformulierung': str}}
    '''
    pd = _optional_module("pandas", "build")
    meta_dir = DATA_META_DIR
    
    data = pd.read_excel(meta_dir / "RGAbkVerz.xls", engine="xlrd")
    letzter_index = data.dropna(how="all").index[-1]

    # Einträge der ersten Spalte sind genau dann Einträge, wenn in der
    # zweiten Spalte ein Eintrag steht und die erste Spalte der
    # nächsten Zeile nicht leer ist 
    abk_list = []
    for i in range(0, letzter_index - 1):
        if not pd.isna(data.iloc[i, 0]) and not pd.isna(data.iloc[i + 1, 0]) and not pd.isna(data.iloc[i, 1]):
            abk_list += [(data.iloc[i, 0], data.iloc[i, 1])]

    # Fängt die letzte Abkürzung ein
    if not pd.isna(data.iloc[letzter_index, 0]) and not pd.isna(data.iloc[letzter_index, 1]):
        abk_list += [(data.iloc[letzter_index, 0], data.iloc[letzter_index, 1])]

    i = 0
    with open(meta_dir / 'Dioc-Abkuerzungen.txt', 'r', encoding="utf-8") as txt_file:
        # Turns lines into abbreviation -solution pairs
        # Example: August.=Augustensis@Augsburg -> (August, Augustensis)
        for line in txt_file:
            if i % 2 == 0:
                line = line.split('.')
                abk_list += [(line[0], line[1][1:].split('@')[0])]
            i += 1

    i = 0

    # Sorts abk_list by length
    abk_list.sort(key=lambda s: len(s[0]))
    abk_list.reverse()
    abk_list = abk_korrigieren(abk_list)

    n = 0
    abk_format = {}
    # Creates a dictionary from the abk_list
    for abk in abk_list:
        abk_format[n] = {'Abkuerzung': abk[0], 'Ausformulierung': abk[1]}
        n += 1

    with open(meta_dir / 'eindeutigeAbk.json', "w", encoding="utf-8") as json_file:
        json.dump(abk_format, json_file, ensure_ascii=False, indent=4)

def reinsert_points(unresolved_text: str, resolved_text: str) -> str:
    '''
    Reinserts "." that had been removed for the regular expression.
    '''
    resolved_text.strip()
    word_list = []
    for word in unresolved_text.replace(',', '').split(' '):
        if word[-1:] == '.' and word != '.' and word not in word_list and re.search(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text):
            split = re.split(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text)
            text = ''
            for n in range(0, len(split) - 1):
                text = text + split[n] + word
            resolved_text = text + split[len(split) - 1]
            word_list += [word]
    return resolved_text


def resolve_text_with_abbreviations(text: str, abk_data: dict) -> str:
    '''
    Resolves abbreviations in a single text string.
    
    Args:
        text (str): The original text with abbreviations
        abk_data (dict): Dictionary containing abbreviation mappings
    
    Returns:
        str: Text with abbreviations resolved
    '''
    # Logic copied from abk_ersetzen function
    resolved_text = text.replace(".", "")
    
    for abk in abk_data:
        abk_kurz = r'\b' + abk_data[abk]['Abkuerzung'] + r'\b'
        abk_lang = abk_data[abk]['Ausformulierung']
        
        resolved_text = re.sub(
            abk_kurz.replace(".", ""),
            abk_lang,
            resolved_text,
            flags=re.IGNORECASE
        )
    
    return reinsert_points(text, resolved_text)

async def resolve_regest_abbreviations_mongodb(regest_id: str) -> bool:
    '''
    Resolves abbreviations for a single regest in MongoDB.
    Adds resolved_header and resolved_subentries fields if not present.
    
    Args:
        regest_id (str): The regest ID to process
        
    Returns:
        bool: True if successful, False otherwise
    '''
    
    # Load abbreviations dictionary
    meta_dir = DATA_META_DIR
    abk_file = meta_dir / 'eindeutigeAbk.json'
    
    if not abk_file.exists():
        print("--> Creating abbreviations dictionary...")
        abk_finden()
    
    with open(abk_file, "r", encoding="utf-8") as abk_json:
        abk_data = json.load(abk_json)
    
    rg_raw = _optional_module("MongoDBAPI.RG_raw", "mongo")
    regest = await rg_raw.get_regest_raw_by_regest_id(regest_id)
    if not regest:
        print(f"Regest {regest_id} not found in MongoDB")
        return False
    
    # Check if already resolved
    if  (hasattr(regest, 'resolved_header') and regest.resolved_header and
        hasattr(regest, 'resolved_subentries') and regest.resolved_subentries):
        print(f"Regest {regest_id} already has resolved fields")
        return True
    
    # Resolve header
    resolved_header = resolve_text_with_abbreviations(regest.header, abk_data)
    
    # Resolve subentries
    resolved_subentries = []
    for subentry in regest.subentries:
        resolved_subentries.append(resolve_text_with_abbreviations(subentry, abk_data))
    
    # Update MongoDB with resolved fields
    updates = {
        'resolved_header': resolved_header,
        'resolved_subentries': resolved_subentries
    }
    
    success = await rg_raw.update_regest_raw(regest.mongo_id, updates)
    if success:
        print(f"Resolved abbreviations for regest {regest_id}")
    else:
        print(f"Failed to update regest {regest_id}")
    
    return success


async def resolve_abbreviations_for_regest_list_mongodb(regest_ids: list[str]) -> dict:
    '''
    Resolves abbreviations for a list of regests in MongoDB.

    Args:
        regest_ids (List[str]): List of regest IDs to process

    Returns:
        dict: Summary of results
    '''
    
    results = {"success": 0, "failed": 0, "already_resolved": 0}
    
    for regest_id in regest_ids:
        try:
            success = await resolve_regest_abbreviations_mongodb(regest_id)
            if success:
                results["success"] += 1
            else:
                results["failed"] += 1
        except Exception as e:
            print(f"Error processing {regest_id}: {e}")
            results["failed"] += 1
    
    return results

if __name__ == "__main__":
    import asyncio
    
    async def main():
    
        # Example usage, might change id to a valid one
        result = await resolve_abbreviations_for_regest_list_mongodb(["10300001"])
        print(f"Result: {result}")
        
    asyncio.run(main())