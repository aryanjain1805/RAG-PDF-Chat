from rag_pipeline import load_pdf, chunk_documents,create_vector_store, generate_answer

docs = load_pdf("data/Final Report.pdf")
chunks = chunk_documents(docs)

vector_db = create_vector_store(chunks)

query = input("Ask something about the PDF: ")

retrieved_docs = vector_db.similarity_search(query)

answer = generate_answer(query, retrieved_docs)

print("\nAnswer:\n")
print(answer)