
from config import DATA_DIR
from data_loader import load_jsonl
from hashlib import sha256


class EvidenceVerifier:

    def __init__(self):

        self.chunks = {}

        for variant in ("plain", "metadata"):

            records = load_jsonl(
                DATA_DIR / "rag" / variant / "chunks.jsonl"
            )

            for record in records:

                self.chunks[record["chunk_id"]] = record

    def verify(self, evidence):

        chunk_id = evidence.get("chunk_id")

        source = self.chunks.get(chunk_id)

        if source is None:

            return {
                "chunk_id": chunk_id,
                "verified": False,
                "reason": "Unknown evidence ID"
            }

        fields = [
            "document_id",
            "source_version",
            "source_start",
            "source_end",
            "text"
        ]

        for field in fields:

            if evidence.get(field) != source.get(field):

                return {
                    "chunk_id": chunk_id,
                    "verified": False,
                    "reason": f"Mismatch in {field}"
                }

        return {
            "chunk_id": chunk_id,
            "verified": True,
            "document_id": source["document_id"],
            "source_version": source["source_version"],
            "passage_hash": sha256(
                source["text"].encode("utf-8")
            ).hexdigest()
        }

    def verify_all(self, evidence_list):

        accepted = []
        rejected = []

        for evidence in evidence_list:

            result = self.verify(evidence)

            if result["verified"]:

                accepted.append(evidence)

            else:

                rejected.append(result)

        return {
            "accepted": accepted,
            "rejected": rejected,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected)
        }


if __name__ == "__main__":

    verifier = EvidenceVerifier()

    original = next(iter(verifier.chunks.values()))

    valid = original.copy()

    modified = original.copy()
    modified["text"] = "Fabricated legal evidence"

    unknown = original.copy()
    unknown["chunk_id"] = "fake-citation-001"

    tests = [
        ("Original evidence", valid, True),
        ("Modified evidence", modified, False),
        ("Unknown citation", unknown, False)
    ]

    passed = 0

    for name, evidence, expected in tests:

        result = verifier.verify(evidence)

        success = result["verified"] == expected

        passed += int(success)

        print(
            name,
            "| Verified:", result["verified"],
            "|", "PASS" if success else "FAIL"
        )

    print(f"\nVerification tests passed: {passed}/{len(tests)}")
