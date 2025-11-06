#!/usr/bin/env python3
"""
Run cloud embeddings benchmark on sample corpus.
"""
import os
import time
import openai
import pickle

def main():
    openai.api_key = os.getenv("OPENAI_API_KEY")
    with open('../data/sample_corpus.txt') as f:
        corpus = [line.strip() for line in f if line.strip()]
    start = time.time()
    response = openai.Embedding.create(input=corpus, model='text-embedding-ada-002')
    embeddings = [d['embedding'] for d in response['data']]
    duration = time.time() - start
    print(f'Computed {len(embeddings)} embeddings in {duration:.2f} seconds')
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/cloud_embeddings.pkl', 'wb') as f:
        pickle.dump({'embeddings': embeddings, 'time': duration}, f)
    print('Saved embeddings to outputs/cloud_embeddings.pkl')

if __name__ == '__main__':
    main()
