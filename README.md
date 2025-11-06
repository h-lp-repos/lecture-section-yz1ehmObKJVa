# Summary, Recommendations, and Next Steps

## Summary

This repository provides materials to systematically compare open-source and cloud-based text embeddings. It includes benchmark notebooks, example scripts, sample data, and tools to reproduce embedding benchmarks.

## Recommendations

- For small-scale or experimental setups, prefer cloud embeddings for ease of use and lower upfront effort.
- For production systems with privacy, cost control, or customization requirements, use open-source embeddings.
- Consider a hybrid approach: use open-source for bulk queries and cloud for specialized queries.

## Next Steps

1. Run the notebooks to benchmark embeddings locally and on cloud.
2. Adapt scripts to your own data and models.
3. Integrate FAISS index building into your search pipeline.
4. Document versions, parameters, and environment details for reproducibility.

## Repository Structure

```
.
├── README.md
├── .gitignore
├── requirements.txt
├── data
│   ├── README.md
│   ├── sample_corpus.txt
│   └── sample_labels.csv
├── notebooks
│   ├── README.md
│   ├── 01-benchmark-open-source-embeddings.ipynb
│   ├── 02-benchmark-cloud-embeddings.ipynb
│   └── 03-evaluate-semantic-quality.ipynb
└── scripts
    ├── README.md
    ├── run_local_embeddings.py
    ├── run_cloud_embeddings.py
    ├── evaluate_quality.py
    └── build_index.py
```

## Setup

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### For cloud embeddings

Set `OPENAI_API_KEY` environment variable before running cloud scripts or notebooks.
