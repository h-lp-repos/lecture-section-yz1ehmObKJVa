#!/usr/bin/env python3
"""
Build a FAISS index from local embeddings for the sample corpus.
"""
import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    with open('../data/sample_corpus.txt') as f:
        corpus = [line.strip() for line in f if line.strip()]
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(corpus, batch_size=32, show_progress_bar=True)
    d = len(embeddings[0])
    index = faiss.IndexFlatL2(d)
    index.add(np.array(embeddings).astype('float32'))
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/faiss_index.pkl', 'wb') as f:
        pickle.dump(index, f)
    print(f'FAISS index built with {index.ntotal} vectors')

if __name__ == '__main__':
    main()
