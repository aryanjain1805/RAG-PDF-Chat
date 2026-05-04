from rag_pipeline import load_pdf, chunk_documents

docs = load_pdf("data/Final Report.pdf")
chunks = chunk_documents(docs)

print("Total pages:", len(docs))
print("Total chunks:", len(chunks))

print("\nFirst chunk:\n")
print(chunks[0].page_content[:300])