# %%
# PRE-Lab study

# TRANSFORMERS
# A transformer takes a sequence of tokens and guesses which token would come next
# for example if i input [I only slept 3 hours and so I am]
# our model will use softmax to give us a probability of what token might come next
# in this case we expect the token tired to have a reasonably high value
# but whats even cooler is itll predict what comes after every token so
# this one string can make it have to predict 9 times (once after every word)

# Causal attention is the concept of not letting the model see the token ahead
# of what its predicting or else it would just always guess that next token rather
# than learning the actual relation

# But what exactly is a token
# its essentially a numerical ID representing chunks of text
#
# We can then use embeddings to take those IDs and turn them into vectors
# for example cat might have id 12 and dog id 45 but that doesnt tell us anything
# about their relation thus we turn it into embeddings

# Token	Representation
# cat	[0.8, 0.6, 0.2]
# dog	[0.7, 0.5, 0.3]

# this gives the model multiple numeric dimensions it can use to learn relations
# between tokens
# The model can adjust these numbers to make the representation more useful
# The embeddings dont have fixed dimensions we can make it whatever we want
# we look at combinations of dimensions to determine which objects are related
# or not the idea is if we plot a graph of those dimensions similar objects end up
# close together

# %%
import torch as t
import torch.nn as nn

# 5 here is the number of tokens the embedding layer can accept
# 3 how many numbers we use to represent each token (thus why it splits in 3)
embedding = nn.Embedding(5, 3)
token = t.tensor(4)  # thus this can only be between 0 and 4 because we have 5 as
# max num of tokens in the embedding layer and indexs start at 0

vector = embedding(token)

print(vector)


# Embeddings transform token IDs into learned vectors of n dimensions, allowing the
# model to represent and learn relationships between tokens. We combine two
# embeddings: a token embedding, which represents what token was used, and a positional
# embedding, which represents where it appeared in the sequence. Their sum gives the
# transformer information about both what was said and when it was said.


# So now we have a tensor containing the token embedding and the positional embedding
# X = Epos + Etok

# Suppose its shape is (1, 4, 3)
# that means we have 1 sequence (one string)
# 4 token positions
# 3 numbers per token

# But what do we do with this tensor ? We pass it through transformer layers
# Each layer contains two main components
#   1. an attention mechanism which allows tokens to exchange information
#   2. an mlp which processes information at each token position
#

# Attention : we're looking for relations between words. For example, in the string
# "The cat ran all day and so it is tired." we might want to gather extra  information
# on the token it and try to find that it represents The cat

# Think of a library
# Query (Q) : What information am I searching for ?
# Key (K) : What information does each available item advertise about itself.

# Applied to our sentence:
# - "it" produces a query looking for a possible referent.
# - "cat" produces a key that might match that query
# - "tired" might also produce a key but that matches less
