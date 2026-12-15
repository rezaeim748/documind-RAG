# Hybrid RAG and Evaluation Methodology

Retrieval-Augmented Generation (RAG) grounds language model answers in external documents rather than relying solely on parametric memory. Combining lexical Okapi BM25 retrieval with dense or TF-IDF vector cosine similarity via Reciprocal Rank Fusion (RRF) improves robustness across both exact technical terms and semantic paraphrases.

Evaluating a RAG system requires separating retrieval quality from generation quality. Standard retrieval metrics include Recall@k (whether the expected source document appears in the top k chunks) and Mean Reciprocal Rank (MRR), which rewards placing the relevant chunk at rank 1.

For answer generation, citation grounding rate verifies that factual statements include explicit inline source markers such as [1] or [2], while latency tracking ensures interactive responsiveness for end users.
