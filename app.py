from rag_pipeline import load_pdf

docs = load_pdf("data/Final Report.pdf")

print("Total pages:", len(docs))
print(docs[0].page_content[:500])