
import json
from config import DATA_DIR
from data_loader import load_json, load_jsonl


story_dir = DATA_DIR / "story"

workspace = load_json(
    story_dir / "initial_workspace.json"
)

events = load_jsonl(
    story_dir / "events.jsonl"
)

requests = load_jsonl(
    story_dir / "requests.jsonl"
)

print("===== INITIAL WORKSPACE =====")

print(json.dumps(
    workspace,
    indent=2,
    ensure_ascii=False
))

print("\n===== EVENT STRUCTURE =====")

print("Total events:", len(events))

for event in events:

    print(json.dumps(
        event,
        ensure_ascii=False
    ))

print("\n===== FIRST REQUEST =====")

print(json.dumps(
    requests[0],
    indent=2,
    ensure_ascii=False
))

print("\nTotal requests:", len(requests))

print("\nWorkspace inspection completed")
