# Embedding
## Table of contents
- [Embedding](#embedding)
  - [Table of contents](#table-of-contents)
  - [About](#about)
  - [Prerequisites](#prerequisites)
  - [Functionalities](#functionalities)
    - [embed\_rg](#embed_rg)
    - [retrieve\_top\_similar\_ids](#retrieve_top_similar_ids)
    - [retrieve\_top\_similar\_ids\_to\_sentence](#retrieve_top_similar_ids_to_sentence)
  - [Submodule](#submodule)
  - [Notes](#notes)

## About
In diesem Repository werden die Einträge aus dem Repertorium Germanicum
embedded. Dies kann dazu genutzt werden um nach Einträgen mit hoher
semantischer Ähnlichkeit zu suchen. 

Beispiel: Semantische Ähnlichkeit
Satz 1: 'Ich gehe bei gutem Wetter gerne spazieren.'
Satz 2: 'Bald sind meine Tomaten reif.'
Satz 3: 'Wenn die Sonne scheint bin ich gerne draußen.'
-> Satz 1 und 3 haben eine höhere semantische Übereinstimmung

Die semantische Ähnlichkeit wird in der Regel als Zahl zwischen 0 und 1
dargestellt.
Bei einer Übereinstimmung von 100% (also 1) handelt es sich um zweimal
den gleichen Satz.

Die erstellten Embeddings werden als faiss Vector Stores gepeichert.

## Prerequisites
Es wird eine Python Installation benötigt.

Windows:
Klone das Repository auf dein lokales Gerät und führe die setup_env.bat
Datei aus um eine virtuelle Umgebung zu erstellen und in dieser die
benötigten Pakete zu installieren.
Je nach Python Installation muss in der bat Datei eventuell 'py' durch
'python' oder 'py3' ersetzt werden.

Alternative: 
1. Clone this repository to your local device.  
   **Alternatively:** If you don't have Git installed, download the project as a .zip file and extract all data into a folder.
3. [Create and activate a virtual environment](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonVenv.md) in your project folder.
4. [Initialize your submodules](https://github.com/HisQu/.github-private/tree/Datenflix007-patch-1/git-guide#2-submodules)
5. [Install all required python packages](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonRequiermentsText.md) using `pip install -r requirements.txt` in your source path.

## Functionalities
### embed_rg
embed_rg takes a list of rg volumes, embeds the individual entries
using a given SentenceTransformer embedding model and saves them 
in a FAISS vectorstore. 
As this takes a while, the method examines whether the vectorstore
for the spezific embedding model already exists and only embeds volumes
which are not yet in the vectorstore.

If resolved is set on True embed_rg will embed the regests with
resolved abbreviations. In case this is needed the method will run the
resolving_abbreviations script. 

Example:
```
model = SentenceTransformer('all-mpnet-base-v2')
# Embed rg1 and rg3 using the 'all-mpnet-base-v2' SentenceTransformer
embed_regest([1, 3], model, 'all-mpnet', True)
```

### retrieve_top_similar_ids
Retrieves the top-N most similar entries to a given sentence from the specified search space. This method treats each subentry (sublemma) of the inquiry ID as its own search vector.
The found results are merged in a multi-stage procedure, that takes into account the relevance of a hit as well as the importance and diversity of the subentries. Longer subentries are treated with higher importance, as they are more likely to have more important information.

Example:
Searches the Top 3 most similar IDs in range(10100001, 10102998) to the input ID '10700002' using the vectorstore of the all-mpnet-base-v2 SentenceTransformer with resolved abbreviations.
```
retrieve_top_similar_ids('10700002', 'all-mpnet', 3, [str(i) for i in range(10100001, 10102998)], True)
```

### retrieve_top_similar_ids_to_sentence
Retrieves the Top-N most similar entries to a given sentence from 
the specified search space.

## Submodule
This repository uses the RG_data repository which transforms the raw
data to json files
## Notes
This repository is still a work in progress.
