# Table of contents
- [Table of contents](#table-of-contents)
- [About](#about)
- [Prerequisites](#prerequisites)
- [Functionalities](#functionalities)
  - [Lemmas (Build for RG Entries)](#lemmas-build-for-rg-entries)
    - [Embedding](#embedding)
    - [Similarity search](#similarity-search)
  - [Sentences](#sentences)
    - [Embedding](#embedding-1)
    - [Similarity Search](#similarity-search-1)
- [Submodules](#submodules)

# About
This repository provides the ability to generate sentence embeddings
for the Repertorium Germanicum.
These embeddings may be used to search entries from within the RG
which have a high semantic similarity to a given lemma.

Example: Semantic similarity
1. Sentence: 'I like to take a walk on sunny days'
2. Sentence: 'My computer does not work at the moment.'
3. Sentence: 'If the sun shone, I would be outside.'
-> Sentence 1 und 3 seem to be more similar than 2 and 3.

Semantic similarity is usually represented as a number between 0
and 1. A similarity of 100% (that is 1) between two sentences means
that the sentences are likely identical.

When using the "all-mpnet-base-v2" SentenceTransformer the sentences 1
and 3 from the example above have a similarity of 55 % percent to each
other, whereas the similarity of the sentences 2 and 3 lies at only 5 %.

The embeddings we create are stored in a faiss vectorstore, as they provide
a fast method for searching for semanticly similar vectores.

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
Due to the structure of the RG entries we implemented the embedding and
similarity search for two different data types: Lemmas and Sentences.
A lemma contains a header and one or more subentries, whereas a
sentence is a string that stands on its own.

## Lemmas (Build for RG Entries)
### Embedding
lemma_embedding() takes a number of json files containing lemmas,
embeds the individual entries using a SentenceTransformer embedding
model and saves them in a FAISS vectorstore. 
As this takes a while, the method examines whether the vectorstore
for the spezific embedding model already exists and only embeds volumes
which are not yet in the vectorstore. 
Each lemma has to have a unique id number.

Example:
```
model = SentenceTransformer('all-mpnet-base-v2')
# Embed rg1 and rg3 using the 'all-mpnet-base-v2' SentenceTransformer
lemma_embedding([1, 3], model, 'all-mpnet', True)
```

### Similarity search
lemma_similarity_search() retrieves the top-N most similar entries to a
given lemma id from the specified search space. This method treats each
subentry (sublemma) of the inquiry ID as its own search vector.
The found results are merged in the selection_logic().

Returns a list of tuples (Lemma_ID, similarity)

Example:
Searches the Top 3 most similar IDs in range(10100001, 10102998) to the
input ID '10700002' using the vectorstore of the all-mpnet-base-v2
SentenceTransformer with resolved abbreviations.
```
retrieve_top_similar_ids('10700002', 'all-mpnet', 3, [str(i) for i in range(10100001, 10102998)], True)
```
## Sentences
### Embedding
sentence_embedding() embeds the entries of a list[str]. The data
divition in "sentences" should happen upstream, as the best divition
method is highly dependent on the data.
The new embedding data will be appended to the vectorstore in case it
already exists. Each entry from the list will be added to the store
with the id k + n + 1, k being the highest id of a vector that was already
in the store and n being the position of the sentence in the list.
It is recommended to keep track of those positions (for example with a
dictionary) to be able to interpret the data returned by
sentece_similarity_search().

Example:
```
text_lst = ["I have a car", "I love sunshine", "Tommorow I will be going to the swimming pool", "You are cooking"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = PROJECT_ROOT / 'sentence_store'
embed_data(text_lst, SentenceTransformer('all-mpnet-base-v2'), INDEX_PATH)
```

### Similarity Search
Retrieves the top-N most similar entries to a given sentence. The
sentence will not be added to the vector store.
Sentence similarity can be performed on a vector store containing rg
volumes.

Returns a list of tuples (Lemma_ID, similarity)

Example:
```
model = SentenceTransformer("all-mpnet-base-v2")
sentence = 'The weather is gread today'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = PROJECT_ROOT / 'sentence_store'
# Searches for the top 3 most similar hits.
sentence_search(sentence, INDEX_PATH, 3, model)
```

# Submodules
This repository uses the RG_data repository which transforms the raw
data to json files
