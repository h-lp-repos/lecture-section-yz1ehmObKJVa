#!/usr/bin/env python3
"""
Evaluate correlation between human labels and embedding similarities.
"""
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr

def main():
    df = pd.read_csv('../data/sample_labels.csv')
    model = SentenceTransformer('all-MiniLM-L6-v2')
    sentences = list(df['text1']) + list(df['text2'])
    embeddings = model.encode(sentences, batch_size=32, show_progress_bar=True)
    n = len(df)
    emb1 = embeddings[:n]
    emb2 = embeddings[n:]
    sims = [float(cosine_similarity([e1], [e2])[0][0]) for e1, e2 in zip(emb1, emb2)]
    df['similarity'] = sims
    corr, p = pearsonr(df['label'], df['similarity'])
    print(f'Pearson correlation: {corr:.4f} (p-value: {p:.4g})')

if __name__ == '__main__':
    main()
