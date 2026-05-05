from rag_pipeline import load_pdf, chunk_documents,create_vector_store

docs = load_pdf("data/Final Report.pdf")
chunks = chunk_documents(docs)

vector_db = create_vector_store(chunks)

query = "What is this document about?"

results = vector_db.similarity_search(query)

print("\nTop result:\n")
print(results[0].page_content[:300])