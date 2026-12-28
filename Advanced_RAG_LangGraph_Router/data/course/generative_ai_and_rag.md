# Generative AI and retrieval augmented generation

Generative AI models produce new text, code, or other content from patterns learned during training. A large language model can answer many questions, but its knowledge may be incomplete or out of date.

Retrieval augmented generation (RAG) adds relevant external documents to a question before asking the language model to answer. A typical RAG flow loads documents, splits them into chunks, converts chunks to embeddings, stores them in a vector database, retrieves relevant chunks for a question, and asks the model to answer from those chunks. Retrieval can improve grounding, but it does not guarantee that every answer is correct.

Dense retrieval compares embedding vectors to find passages with similar meaning. BM25 is a sparse keyword retrieval method that rewards useful term matches. Hybrid search combines dense and sparse results. A reranker then scores each query-passage pair to improve the order of the candidate passages.
