"""Caption read-out: turn a text mode back into a real sentence.

A text mode is a vector in CLIP space, and the distilled artifact has to be a
sentence.  We retrieve rather than generate: the caption whose embedding is
closest to the mode is the one the mode stands for.
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def nearest_neighbor(sentences, query_embeddings, database_embeddings):
    """For each query embedding, the sentence whose embedding has the highest cosine."""
    similarities = cosine_similarity(query_embeddings, database_embeddings)
    most_similar_indices = np.argmax(similarities, axis=1)
    return [sentences[i] for i in most_similar_indices]
