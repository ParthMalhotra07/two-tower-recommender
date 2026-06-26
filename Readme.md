# Two-Tower Recommendation System

Neural retrieval model built on the MovieLens 20M dataset.

## Architecture
- Two-tower neural network: separate user and item encoders
- 64-dim embeddings → Dense(64) → Dropout → Dense(32) → L2 Normalize
- Dot product similarity → Sigmoid output
- 9M trainable parameters

## Results
| Metric | Value |
|---|---|
| NDCG@10 | 0.96 |
| Precision@10 | 0.16 |
| Recall@10 | 0.99 |
| AUC-ROC | 0.72 |
| Movies Indexed (FAISS) | 15,374 |

## Tech Stack
Python • TensorFlow • FAISS • NumPy • Pandas • Scikit-learn

## Dataset
[MovieLens 20M](https://grouplens.org/datasets/movielens/20m/) — 20 million ratings, 138K users, 27K movies