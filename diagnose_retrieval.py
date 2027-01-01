
from vector_store import VectorStoreService
from config import TOP_K


QUESTIONS = {
    "RELEVANT": (
        "What approaches are recommended for multilingual resume matching?"
    ),
    "PARTIALLY RELEVANT": (
        "How does the paper evaluate ranking performance?"
    ),
    "IRRELEVANT": (
        "What are the company's office locations and annual revenue?"
    ),
}


def diagnose_retrieval():
    service = VectorStoreService()
    vectorstore = service.load()

    if vectorstore is None:
        print("No FAISS index found.")
        return

    print("FAISS metric type:", vectorstore.index.metric_type)
    print("TOP_K:", TOP_K)

    for category, question in QUESTIONS.items():
        print("\n" + "=" * 70)
        print(f"{category}: {question}")
        print("=" * 70)

        matches = vectorstore.similarity_search_with_score(
            question,
            k=TOP_K,
        )

        if not matches:
            print("No matching documents found.")
            continue

        for rank, (document, distance) in enumerate(matches, start=1):
            metadata = document.metadata

            print(f"\nRank: {rank}")
            print(f"Distance: {float(distance):.4f}")
            print(f"Source: {metadata.get('source_file')}")
            print(f"Page: {metadata.get('page')}")
            print(f"Chunk ID: {metadata.get('chunk_id')}")
            print(f"Content: {document.page_content[:250]}")


if __name__ == "__main__":
    diagnose_retrieval()
