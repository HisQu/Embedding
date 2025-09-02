# Table of contents
- [Table of contents](#table-of-contents)
- [Embeddings](#embeddings)
- [Sentence embeddings](#sentence-embeddings)
- [SentenceTransformers](#sentencetransformers)
  - [1. Tokenizing the input sentence](#1-tokenizing-the-input-sentence)
  - [2. Process the tokens through the model](#2-process-the-tokens-through-the-model)
  - [3. Calculating the mean of the token embeddings](#3-calculating-the-mean-of-the-token-embeddings)
  - [4. Normalizing the embeddings to a unit length](#4-normalizing-the-embeddings-to-a-unit-length)
# Embeddings
An embedding assigns a symbol, for example a word to a vector. This
is mainly used in machine learning and is an abstract representation
of the meaning of a symbol.

A really simple kind of embedding is bag-of-words where each symbol is
assigned a random discrete value.
For example the sentence "The sun is shining" may be turned into
$$<43213, 125, 64, 5643>$$

# Sentence embeddings
Sentence embeddings are vector representations of a sentence.
We want to use sentence embeddings to search for semanticly similiar
entries in the Repertorium Germanicum.

# SentenceTransformers
We are using the Python module SentenceTransformers for our embeddings,
as they are simple and intuitive way to create embeddings with the 
[hugging face models](https://huggingface.co/models).
Huggingface provides a number of different embedding models including some
which were trained on latin.

The sentence transformers process is as followed:
## 1. Tokenizing the input sentence
When using transformers we are splitting the text in tokens instead of
words. The way the data is split is model-specific and is a 
deterministic process - a model will always split a certain word in the
same way. Now each token is turned into a embedding. 
Now we have several different vectors with the same dimension.
## 2. Process the tokens through the model
Now each token is turned into a embedding which creates multiple
different vectors with the same dimension.
## 3. Calculating the mean of the token embeddings
The generated vectors now go through pooling, which combines them into
one vector. Sentence transformers usually use mean or max pooling. Mean
pooling means averaging all the sentences token embeddings and max
pooling takes the maximum value of each dimension of the embeddings.
## 4. Normalizing the embeddings to a unit length
Since we are searching for semantic similarity it is important to
normalize the vectors as this ensures that eauch vector contributes
equally to the similarity when computing the euclidian distance.