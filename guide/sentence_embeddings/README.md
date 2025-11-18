# Table of contents
- [Table of contents](#table-of-contents)
- [Embeddings](#embeddings)
  - [Sentence embeddings](#sentence-embeddings)
- [SentenceTransformers](#sentencetransformers)
  - [1. Tokenizing the input sentence](#1-tokenizing-the-input-sentence)
  - [2. Process the tokens through the model](#2-process-the-tokens-through-the-model)
    - [Contextual differences](#contextual-differences)
  - [3. Calculating the mean of the token embeddings](#3-calculating-the-mean-of-the-token-embeddings)
    - [Different types of pooling](#different-types-of-pooling)
    - [Changing the pooling method](#changing-the-pooling-method)
  - [4. Normalizing the embeddings to a unit length](#4-normalizing-the-embeddings-to-a-unit-length)

# Embeddings
An embedding assigns a symbol, for example a word to a vector. This
is mainly used in machine learning and is an abstract representation
of the meaning of the embedded symbol.

A really simple kind of embedding is bag-of-words where each symbol is
assigned a random discrete value.
For example the sentence "The sun is shining" may be turned into
\<43213, 125, 64, 5643\>

## Sentence embeddings
Sentence embeddings are vector representations of sequencies of tokens.
We are using them to search for semanticly similiar entries in the
Repertorium Germanicum or similar data sets.

# SentenceTransformers
The Python module SentenceTransformers provide simple and intuitive way
to create  sentence embeddings with the
[hugging face models](https://huggingface.co/models).
Huggingface provides a number of different embedding models including some
which were trained on latin.

**Example**
```
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

model = SentenceTransformer('all-mpnet-base-v2')
text = "This sentence will be embedded."
vector = model.encode(text)
vector = normalize(np.array(vector).reshape(1, -1), axis=1, norm='l2').astype('float32')
```
The code above does the follwing four steps for us:

## 1. Tokenizing the input sentence
When using transformers we are splitting the text in tokens instead of
words. The way the data is split is model-specific and is a 
deterministic process - a model will always split a spezific
word/sentence in the same way.
After that each token is turned into a embedding. 

**Example**
```
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import util
import torch

tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-mpnet-base-v2')
model = AutoModel.from_pretrained('sentence-transformers/all-mpnet-base-v2')

text = "This sentence is going to be split into chunks"
tokenizer.tokenize(text, add_special_tokens=True)
```
**Output**
```
['<s>', 'this', 'sentence', 'is', 'going', 'to', 'be', 'split', 'into', 'chunks', '</s>']
```
In this case each word is turned into one token. Other models may split
the sentence in even more tokens - for example in syllabels.

The first and last tokens may also change depending on the embedding
model you use.

**Example**: BERT (model: 'bert-base-uncased')

**Output**
```
['[CLS]', 'this', 'sentence', 'is', 'going', 'to', 'be', 'split', 'into', 'chunks', '[SEP]']
```
- \[CLS\]: represents the whole sentence
- \[SEP\]: Seperates sentences

-> Used by BERT for next-sentence prediction

## 2. Process the tokens through the model
Now each token is turned into a embedding which contains multiple
different vectors with the same dimension.

```
encoded_input = tokenizer(text, return_tensors="pt")
model_output = model(**encoded_input)
model_output["last_hidden_state"].shape
```
**Output**
```
torch.Size([1, 11, 768])
```
-> We now have an embedding with 768 values for each token.
The number of values differs for different embedding models.

### Contextual differences
In sentence embeddings each token gets a contextual embedding.

Let's look at the difference between the embeddings for the word 'cat'
in two different sentences:
- 'The cat is lying on the couch.'
- 'The cat is hunting a mouse.'

```
text1 = 'The cat is lying on the couch.'
text2 = 'The cat is hunting a mouse.'

encoded_input1 = tokenizer(text1, return_tensors="pt")
model_output1 = model(**encoded_input1)
encoded_input2 = tokenizer(text2, return_tensors="pt")
model_output2 = model(**encoded_input2)

cat1 = model_output1["last_hidden_state"][0][2]
cat2 = model_output2["last_hidden_state"][0][2]

util.pytorch_cos_sim(cat1, cat2)
```
**Output**
```
tensor([[0.5453]], grad_fn=<MmBackward0>)
```
-> The two embeddings for 'cat' only have a similarity of 54.5 %.

## 3. Calculating the mean of the token embeddings
The generated vectors now go through pooling, which combines them into
one vector. 

```
token_embeddings = model_output["last_hidden_state"]
mean_embedding = torch.mean(token_embeddings, dim=1)
token_embeddings.shape
mean_embedding.shape
```
**Output**
```
torch.Size([1, 11, 768])
torch.Size([1, 768])
```
-> The 11 token vectors were merged into one using mean pooling.

### Different types of pooling
1. Mean pooling  
Averaging all the token embeddings of the sentence  
-> Computational effiency and balanced representation
Default pooling for SentenceTransformers

**Example**  
\[(1, 4), (3, 5), (2, 6)\] turns into \[(2, 5)\]

2. Max pooling  
Taking the maximum value of each dimension of the token embeddings  
-> Best at maximum positive detection

**Example**  
\[(1, 4), (3, 5), (2, 6)\] turns into \[(3, 6)\]

3. \[CLS\] pooling (BERT)  
Using the embedding corresponding to the \[CLS\] token at the beginning
of the sentence

### Changing the pooling method
```
from sentence_transformers import models, SentenceTransformer

transformer = models.Transformer('all-mpnet-base-v2')
pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode="max")

model = SentenceTransformer(modules=[transformer, pooling])
```

## 4. Normalizing the embeddings to a unit length
The two options we have for calculating similarities on our data
set are the euclidian distance and the cosine similarity. 

Both of these two options have their benefits:
The euclidean distance is better at text classificatioan, whereas the
cosine similarity is better at the retrieval of similar texts to a
given document.

As we are using the euclidean distance for now, we need to normalize
our embeddings to length 1.