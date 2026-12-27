
import numpy as np
from sentence_transformers import SentenceTransformer
from config import DATA_DIR
from data_loader import load_json, load_jsonl


class SemanticRetriever:

    _shared_model = None

    def __init__(self, variant="plain"):

        if variant not in ("plain", "metadata"):
            raise ValueError("Invalid retrieval variant")

        self.variant = variant

        config = load_json(
            DATA_DIR / "rag" / "encoder.json"
        )

        if SemanticRetriever._shared_model is None:

            print("Loading embedding model...")

            SemanticRetriever._shared_model = SentenceTransformer(
                config["model_id"],
                revision=config["compatible_query_encoder_revision"],
                device="cpu"
            )

        self.model = SemanticRetriever._shared_model

        self.chunks = load_jsonl(
            DATA_DIR / "rag" / variant / "chunks.jsonl"
        )

        self.embeddings = np.load(
            DATA_DIR / "rag" / variant / "embeddings.npy"
        )

        expected_shape = (
            len(self.chunks),
            config["dimension"]
        )

        if self.embeddings.shape != expected_shape:
            raise ValueError("Embedding shape mismatch")

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        self.embeddings = (
            self.embeddings / np.maximum(norms, 1e-12)
        )

    def search(self, query, top_k=5):

        if not query.strip() or top_k <= 0:
            return []

        # Generate query embedding
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        # Calculate cosine similarity
        scores = self.embeddings @ query_embedding

        # Rank passages
        indices = np.argsort(scores)[::-1]

        # Ensure evidence diversity
        selected_indices = []
        document_counts = {}

        for index in indices:

            document_id = self.chunks[index]["document_id"]

            count = document_counts.get(document_id, 0)

            # Maximum two passages per document
            if count >= 2:
                continue

            selected_indices.append(index)

            document_counts[document_id] = count + 1

            if len(selected_indices) >= top_k:
                break

        # Prepare retrieval results
        results = []

        for index in selected_indices:

            chunk = self.chunks[index]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "source_version": chunk["source_version"],
                "source_start": chunk["source_start"],
                "source_end": chunk["source_end"],
                "text": chunk["text"],
                "score": float(scores[index])
            })

        return results


if __name__ == "__main__":

    query = "contract breach compensation"

    for variant in ("plain", "metadata"):

        print("\nRetrieval variant:", variant)

        retriever = SemanticRetriever(variant)

        results = retriever.search(query, top_k=5)

        for result in results:

            print("\nChunk ID:", result["chunk_id"])
            print("Document ID:", result["document_id"])
            print("Score:", result["score"])
            print("Text:", result["text"][:200])

        unique_documents = len({
            result["document_id"]
            for result in results
        })

        print("\nTotal passages:", len(results))
        print("Unique documents:", unique_documents)
