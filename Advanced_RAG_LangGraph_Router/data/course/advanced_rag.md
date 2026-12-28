# Advanced RAG Techniques

Advanced RAG improves retrieval and answer generation through additional processing steps.

Query rewriting changes a question into a form that may retrieve more relevant documents.

Reranking reorders retrieved passages based on their relevance to the question.

Contextual compression reduces retrieved content to the most useful information.

A relevance grader checks whether a retrieved passage is useful for answering the question.

If retrieval does not find useful information, a system can retry with a rewritten query. The number of retries should be limited.
