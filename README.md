# Table of contents
- [Table of contents](#table-of-contents)
- [About](#about)
- [Prerequisites](#prerequisites)
- [Functionalities](#functionalities)
  - [embed\_rg](#embed_rg)
  - [retrieve\_top\_similar\_ids](#retrieve_top_similar_ids)
  - [retrieve\_top\_similar\_ids\_to\_sentence](#retrieve_top_similar_ids_to_sentence)
  - [selection\_logic](#selection_logic)
- [Submodules](#submodules)
- [Notes](#notes)

# About
This repository provides sentence embeddings for the Repertorium
Germanicum.
These embeddings may be used to search entries with a high semantic
similarity to a given lemma.

Example: Semantic similarity
1. Sentence: 'I like to take a walk on sunny days'
2. Sentence: 'My computer does not work at the moment.'
3. Sentence: 'If the sun shone, I would be outside.'

-> Sentence 1 und 3 seem to have more semantic similarity.

Semantic similarity is usually represented as a number between 0
and 1. A similarity of 100% (that is 1) between two sentences means
that the sentences are similar.

The embeddings we create are stored in a faiss vectorstore, as they provide
a fast metod for searching for semantic smilar vectores.

Please consult the guide directory for the tutorial or more detailed
information about sentence embeddings and faiss vectorstores.

# Prerequisites
A python installation is needed.

On windows:
Clone the reopository on your local device and execute the
setup_env.bat file to create a virtual environment containing the required packages.
Depending on your python installation you may need to change
'python' to 'py' in the .bat file. A long term solution would be to
install an alias on your device which recognizes python as py.

Alternative: 
1. Clone this repository to your local device.  
   **Alternatively:** If you don't have Git installed, download the project as a .zip file and extract all data into a folder.
2. [Create and activate a virtual environment](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonVenv.md) in your project folder.
3. [Initialize your submodules](https://github.com/HisQu/.github-private/tree/Datenflix007-patch-1/git-guide#2-submodules)
4. [Install all required python packages](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonRequiermentsText.md) using `pip install -r requirements.txt` in your source path.

# Functionalities
A short overview over main functionalities provided by this repository:
## embed_rg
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
## retrieve_top_similar_ids
Retrieves the top-N most similar entries to a given lemma id from the
specified search space. This method treats each subentry (sublemma) of
the inquiry ID as its own search vector.
The found results are merged in [selection_logic](#selection_logic)

Returns a list of tuples (Lemma_ID, most_similar sublemma, similarity)

Example:
Searches the Top 3 most similar IDs in range(10100001, 10102998) to the
input ID '10700002' using the vectorstore of the all-mpnet-base-v2
SentenceTransformer with resolved abbreviations.
```
retrieve_top_similar_ids('10700002', 'all-mpnet', 3, [str(i) for i in range(10100001, 10102998)], True)
```


## retrieve_top_similar_ids_to_sentence
Retrieves the top-N most similar entries to a given sentence. Because
the sentence gets embedded in the function it does not need to be an
entry from the Repertorium Germanicum.

The top hits are selected via [selection_logic()](#selection_logic)
Returns a list of tuples (Lemma_ID, most_similar sublemma, similarity)

## selection_logic
selection_logic() generates a list containing the top n similarity
hits for a set of queries and their adjacent top hits in a two step
selection procedure.

Selection_logic() is able to take multiple queries which each have
their own set of top hits and evaluates the importance of each hit
based on its score as well as the amount of times it was found and the
importance of the sublemmas that found them.

In the first selection level each sublemma, beginning with the longest
has the chance to contribute its single best hit as long as the list
does not exceed the specified length. In case multiple sublemmas point
to the same lemma the higher similarity score is kept. The first level
prioritizes the best hits that were found by the longer sublemmas.

In case fewer than n hits were collected in level 1 the remaining slots
are filled with the top candidates generated in level 2:
Each candidate is scored based on the sum of len(sublemma) x similarity
score across all sublemmas that retrieved them. The 2nd level
prioritizes hits that were called by multiple sublemmas.

selection_logic() parameters:
- query_info_list contains the vector ID of the header and each of the sublemmas
- results_per_query is a list of dictionaries which contain queries and their hits.
- n is the number of hits to return

The way selection_logic() is build prioritizes hits that were found
more often over hits that had a higher similarity score, but were found
less in case it runs through the 2nd level (n > amount of queries).

# Submodules
This repository uses the RG_data repository which transforms the raw
data to json files

# Notes
This repository is still a work in progress.
