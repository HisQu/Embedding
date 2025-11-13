# Table of contents
- [Table of contents](#table-of-contents)
- [What is faiss?](#what-is-faiss)
- [Faiss indices](#faiss-indices)
- [Search](#search)
  - [What is similarity search?](#what-is-similarity-search)
  - [Search parameters](#search-parameters)
- [Selection logic](#selection-logic)


# What is faiss?
Faiss is a library for efficient similarity search and clustering of
dense vectors. It contains algorithms that search though sets of vectors
of any size, up to ones that possibly do not fit in RAM. 
It also contains supporting code for evaluation and parameter tuning.

Find the faiss documentation at 
[Faiss Documentation](https://github.com/facebookresearch/faiss/wiki/)

# Faiss indices
Faiss is built around the Index object which encapsulates the set of
database vectors. All vectors in an index need to have the same
dimensionality $d$, which means that we need to generate a vectorstore
for each language model.

Faiss provides many kinds of indices
Out of the many kinds of indices we have chosen to use a "IDMap, Flat"
index:
- IDMap allows adding ids to the vectors which is needed for assigning search results to lemmas
- Flat garanties correct results

We embedd a lemma, by embedding the header and then header + sublemma
for each of the sublemmas. We construct the indeces for the faiss index
by attaching "000" for the header or the sublemma number to the end of
the lemma id. 

# Search
Our main reason for using faiss vectorstores for our embeddings is
their search functionality which enables us to do similarity search on
a large set of vectors in a short amount of time.

## What is similarity search?
When given a set of vectors $x_i$ in dimension $d$, Faiss builds a data 
structure in the RAM containing those vectors. When given a new vector
$x$ with the dimension $d$ it efficiently performs the operation: 
$$j = argmin_i||x - x_i||$$
The content of $|| ||$ is the Euclidean distance ($L^2$) and $j$ is the
vector with the smallest Euclidian distance to $x$.

Faiss can also return the 2nd, 3rd, ..., k-th nearest neighbor or
process several vectors at a time (batch processing). 
Batch processing is faster than searching for several vectors one after
another.

## Search parameters
Searching a given index with xq (a singular or a set of vectors),
k_search, the amount of hits to return and params
  D, I = index.search(xq, k_search, params)
returns the distances and indices of the vectors which were found.

Because we want to provide the users with the option to restrict which
vectors they want as a possible result, we are using the IDSelector
object as a search parameter. IDSelector provides the is_member()
functionality which returns a bool in $O(k)$ with k being the amount of
objects in IDSelector. index.search() calculates the euclidean distance
for vectors which are in IDSelector.

# Selection logic
We implemented a logic to select the top-n most similar hits, which
values result diversity and prioritizes longer sublemmas as they tend
to hold more information. 

In the first selection level each sublemma, beginning with the longest
has the chance to contribute its single best hit as long as the list
does not exceed the specified length. In case multiple sublemmas point
to the same lemma the higher similarity score is kept.

In case fewer than n hits were collected in level 1 the remaining slots
are filled with the top candidates generated in level 2:
Each candidate is scored based on the sum of len(sublemma) x similarity
score across all sublemmas that retrieved them. The 2nd level
prioritizes hits that were called by multiple sublemmas.
