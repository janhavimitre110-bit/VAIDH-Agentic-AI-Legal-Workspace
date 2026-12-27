
import json
from config import DATA_DIR
from data_loader import load_json, load_jsonl


story_dir = DATA_DIR / "story"

scenario = load_json(
    story_dir / "scenario.json"
)

characters = load_json(
    story_dir / "characters.json"
)

documents = load_jsonl(
    story_dir / "documents.jsonl"
)

print("===== MATTER SCENARIO =====")

print(json.dumps(
    scenario,
    indent=2,
    ensure_ascii=False
))

print("\n===== CHARACTERS AND PERMISSIONS =====")

print(json.dumps(
    characters,
    indent=2,
    ensure_ascii=False
))

print("\n===== CLIENT DOCUMENT SCHEMA =====")

print(list(documents[0].keys()))

print("\n===== SAMPLE DOCUMENT =====")

print(json.dumps(
    documents[0],
    indent=2,
    ensure_ascii=False
)[:2500])

print("\nTotal client documents:", len(documents))
