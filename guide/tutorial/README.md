# Table of contents
- [Table of contents](#table-of-contents)
- [Introduction](#introduction)
- [Using embed\_rg()](#using-embed_rg)
- [Using retrieve\_top\_similar\_ids()](#using-retrieve_top_similar_ids)
  - [retrieve\_top\_similar\_ids\_dict()](#retrieve_top_similar_ids_dict)
- [Using retrieve\_top\_similar\_ids\_to\_sentence](#using-retrieve_top_similar_ids_to_sentence)
  - [retrieve\_top\_similar\_ids\_to\_sentence\_dict()](#retrieve_top_similar_ids_to_sentence_dict)
- [Selection\_logic()](#selection_logic)

# Introduction


# Using embed_rg()
embed_rg takes a list of rg volumes, embeds the individual entries
using a given SentenceTransformer embedding model and saves them 
in a FAISS vectorstore. 
As this takes a while, the method examines whether the vectorstore
for the spezific embedding model already exists and only embeds volumes
which are not yet in the vectorstore.

The parameters for embed_rg() are as follows:
- rg_list takes a list of integers. [1, 4, 6, 7] will ensuere that the
  Regest volumes 1, 4, 6, and 7 are embedded. Entering rg_list as None
  leads to the embedding of all rg volumes
- model is the spezific SentenceTransformer you want to use for the
  embeddings. You may find possible models at
  [Hugging Face models](https://huggingface.co/models)
- The model_name is used in the designation of the generated
  vectorstore. We suggest using abbreviations instead of the whole
  model name
- If resolved is set on True embed_rg will embed the regests with
  resolved abbreviations. In case there a no resolved versions of the
  lemmas available the method will run the resolving_abbreviations
  script.

As embedding whole volumes takes a lot of time, we suggest downloading
the vectore stores you need instead in case they are available to you.

Sample usage:
```
embed_regest([3, 5], SentenceTransformer("all-MiniLM-L6-v2"), 'all-mini', False)
```
Embeds the unresoved entries in the rg volumes 3 and 4 using the
all-MiniLM-L6-v2 Sentence transformer and stores them in a vectorestore
called all-mini_unresolved

# Using retrieve_top_similar_ids()
Retrieves the top-N most similar entries to a given lemma id from the
specified search space. This method treats each subentry (sublemma) of
the inquiry ID as its own search vector.
The found results are merged in a multi-stage procedure in 
[selection_logic()](#selection_logic).

Returns a list of tuples (Lemma_ID, most_similar sublemma, similarity)

The function parameters:
- input_id is the lemma id for which you want to search similar entries.
  The function takes input_id as a string
- The model_name is the name of the model which was used to embed the
  vector store you want to use. The function breaks in case the vectorstore
  does not exist
- n is the number of hits you want as a result. The number of returned
  results has a comparatively low influence on the runtime.
- space is the list of entry ids you want to search within. Defining
  space as None leads to the search of all regest volumes.
- The bool resolved determines whether the function uses a vectorstore
  with resolved or unresolved abbreviations

Sample Usage:
```
retrieve_top_similar_ids('10700002', 'all-mpnet', 3, [str(i) for i in range(10100001, 10102998)], True)
```
Searches the Top 3 most similar IDs in range(10100001, 10102998) to the
input ID '10700002' using the vectorstore of the all-mpnet-base-v2
SentenceTransformer with resolved abbreviations.

## retrieve_top_similar_ids_dict()
retrieve_top_similar_ids_list() takes a list of input ids, calls
retrieve_top_similar_ids() for each of those ids and returns a
dictionary that assigns each input their adjacent top n hits.

# Using retrieve_top_similar_ids_to_sentence
Retrieves the top-N most similar entries to a given sentence. Because
the sentence gets embedded in the function it does not need to be an
entry from the Repertorium Germanicum.

The found results are merged in a multi-stage procedure using 
[selection_logic()](#selection_logic).

Function parameters:
- input_sentence is the sting for which the function finds similar
  entries
- model is a Sentence transformer used to embed the input sentence
- model_name is the designation of the vectorstore corresponding to the
  model
- space is the list of entry ids you want to search within. Defining
  space as None leads to the search of all regest volumes.
- The bool resolved determines whether the function uses a vectorstore
  with resolved or unresolved abbreviations

Sample usage:
```
retrieve_top_similar_ids('10700002', 'all-mpnet', 3, [str(i) for i in range(10100001, 10102998)], True)
```
Searches the Top 3 most similar IDs in range(10100001, 10102998) to the
input ID '10700002' using the vectorstore of the all-mpnet-base-v2
SentenceTransformer with resolved abbreviations.

## retrieve_top_similar_ids_to_sentence_dict()
Takes a list of sentences and calls retrieve_top_similar_ids_to_sentence()
for each of them. Returns a dictionary that assigns each input their
adjacent top n hits.

# Selection_logic()
selection_logic() generates a list containing the top n similarity
hits for a set of queries and their adjacent top hits in a two step
selection procedure.

In the first selection level each sublemma, beginning with the longest
has the chance to contribute its single best hit as long as the list
does not exceed the specified length. In case multiple sublemmas point
to the same lemma the higher similarity score is kept.

In case fewer than n hits were collected in level 1 the remaining slots
are filled with the top candidates generated in level 2:
Each candidate is scored based on the sum of len(sublemma) x similarity
score across all sublemmas that retrieved them. The 2nd level
prioritizes hits that were called by multiple sublemmas.

ausführlicher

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