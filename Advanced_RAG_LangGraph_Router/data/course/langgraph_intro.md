# LangGraph introduction

LangGraph represents an application as a graph. A node is a Python function that performs one step. An edge says which node runs next. A conditional edge chooses the next node using the current state.

In this Student Assistant, the graph state stores the question, its category, retrieved documents, the draft answer, and the grounding result. The classifier routes institute and course questions to Qdrant, current-information questions to web search, and general coding questions to the language model.
