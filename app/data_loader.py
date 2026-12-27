import json
from config import DATA_DIR


def load_json(relative_path):
    path = DATA_DIR / relative_path

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(relative_path):
    path = DATA_DIR / relative_path

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


if __name__ == "__main__":
    judgments = load_jsonl("documents/judgments.jsonl")
    events = load_jsonl("story/events.jsonl")
    questions = load_jsonl("research/questions.jsonl")

    print("Data loaded successfully")
    print("Legal judgments:", len(judgments))
    print("Story events:", len(events))
    print("Research questions:", len(questions))