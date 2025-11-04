'''
This module handles abbreviation resolution for regest volumes.
It processes and expands abbreviations in the Reportorium Germanicum data.
'''
import json
import pandas as pd
import re
from pathlib import Path

# Use the same directory structure as lemma_embedding.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RG_JSON_DIR = DATA_DIR / "rg_json"
DATA_META_DIR = DATA_DIR / "meta"

def abk_korrigieren(abk_list: list[tuple[str, str]]) -> list[tuple[str, str]]:
    '''
    Korrigiert Abkürzungsauflösungen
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
    Erstellt eine json Datei, mit eindeutigen Abkürzungen die in den
    Regesten verwendet werden
    
    Verwendete Dateien:
    ./data/meta/RGAbkVerz.xls
    ./data/meta/Dioc-Abkuerzungen.txt
    
    Die Abkürzungen werden in absteigender Länge sortiert, damit lange
    Abkürzungen wie zum Beispiel 'o. fr. herem. s. Aug.' aufgelöst
    werden, bevor einzelne enthaltene Wörter auf gelöst werden und die
    Abkürzung nicht mehr erkannt wird
    
    Schema der erstellten json Datei ./data/meta/eindeutigeAbk.json:
    {int: {'Abkuerzung': str, 'Ausformulierung': str}}
    '''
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

def punkte_einfuegen(unresolved_text: str, resolved_text: str) -> str:
    '''
    Fügt die Punkte die für die regulären Ausdrücke entfernt wurden wieder ein.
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

def abk_ersetzen(input_path: Path, output_path: Path):
    '''
    Formuliert eindeutige Abkürzungen in der eingegebenen Regeste aus.
    Hierfür wird ./data/meta/eindeutigeAbk.json verwendet
    '''
    meta_dir = DATA_META_DIR
    
    with open(meta_dir / 'eindeutigeAbk.json', "r", encoding="utf-8") as abk_json:
        abk_data = json.load(abk_json)

    with open(input_path, 'r', encoding="utf-8") as rg:
        rg_data = json.load(rg)

    rg_keys = list(rg_data.keys())

    for key in rg_keys:
        rg_data[key]['header']['resolved_text'] = rg_data[key]['header']['text'].replace(".", "")

        if 'subentries' in rg_data[key]:
            key_subentries = list(rg_data[key]['subentries'])
        else: key_subentries = []

        for subentry in key_subentries:
            rg_data[key]['subentries'][subentry]['resolved_text'] = rg_data[key]['subentries'][subentry]['text'].replace(".", "")

        for abk in abk_data:
            abk_kurz = r'\b' + abk_data[abk]['Abkuerzung'] + r'\b'
            abk_lang = abk_data[abk]['Ausformulierung']

            rg_data[key]['header']['resolved_text'] = re.sub(
                abk_kurz.replace(".", ""),
                abk_lang,
                rg_data[key]['header']['resolved_text'],
                flags=re.IGNORECASE)

            for subentry in key_subentries:
                rg_data[key]['subentries'][subentry]['resolved_text'] = re.sub(
                    abk_kurz.replace(".", ""),
                    abk_lang,
                    rg_data[key]['subentries'][subentry]['resolved_text'],
                    flags=re.IGNORECASE)

        rg_data[key]['header']['resolved_text'] = punkte_einfuegen(
            rg_data[key]['header']['text'], rg_data[key]['header']['resolved_text'])

        for subentry in key_subentries:
            rg_data[key]['subentries'][subentry]['resolved_text'] = punkte_einfuegen(
                rg_data[key]['subentries'][subentry]['text'],
                rg_data[key]['subentries'][subentry]['resolved_text'])

    with open(output_path, "w", encoding="utf-8") as rg_ausform:
        json.dump(rg_data, rg_ausform, ensure_ascii=False, indent=4)

def resolve_abbreviations_for_all_rg():
    '''
    Ersetzt die Abkürzungen in allen Regesten
    '''
    rg_json_dir = DATA_RG_JSON_DIR
    
    # First ensure abbreviations dictionary exists
    meta_dir = DATA_META_DIR
    abk_file = meta_dir / 'eindeutigeAbk.json'
    
    if not abk_file.exists():
        print("--> Creating abbreviations dictionary...")
        abk_finden()
    
    for i in range(1, 11):
        input_path = rg_json_dir / f'rg{i}.json'
        output_path = rg_json_dir / f'rg{i}.json'
        if input_path.exists():
            abk_ersetzen(input_path, output_path)
            print(f"✅ Resolved abbreviations in rg{i}")

if __name__ == "__main__":
    resolve_abbreviations_for_all_rg()