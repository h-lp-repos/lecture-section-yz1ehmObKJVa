#!/usr/bin/env python3
"""
Run local embeddings benchmark on sample corpus.
"""
import time
from sentence_transformers import SentenceTransformer
import os

def main():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    with open('../data/sample_corpus.txt') as f:
        corpus = [line.strip() for line in f if line.strip()]
    start = time.time()
    embeddings = model.encode(corpus, batch_size=32, show_progress_bar=True)
    print(f'Computed {len(embeddings)} embeddings in {time.time() - start:.2f} seconds')
    os.makedirs('outputs', exist_ok=True)
    import pickle
    with open('outputs/local_embeddings.pkl', 'wb') as f:
        pickle.dump(embeddings, f)
    print('Saved embeddings to outputs/local_embeddings.pkl')

if __name__ == '__main__':
    main()
