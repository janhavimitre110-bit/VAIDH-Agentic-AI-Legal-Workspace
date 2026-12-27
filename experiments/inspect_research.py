
import sys
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "app"))

from config import DATA_DIR
from data_loader import load_jsonl


def main():

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    print("===== OFFICIAL RESEARCH QUESTIONS =====")

    for question in questions:

        print("\n" + "=" * 60)

        print(json.dumps(
            question,
            indent=2,
            ensure_ascii=False
        ))

    print("\nTotal research questions:", len(questions))

    print("Research inspection completed")


if __name__ == "__main__":

    main()
