from data_loader import load_jsonl

datasets = {
    "Judgments": "documents/judgments.jsonl",
    "Story events": "story/events.jsonl",
    "Research questions": "research/questions.jsonl",
    "RAG chunks": "rag/plain/chunks.jsonl"
}

for name, path in datasets.items():
    records = load_jsonl(path)

    print(f"\n--- {name} ---")
    print("Total records:", len(records))
    print("Available fields:", list(records[0].keys()))