
from config import DATA_DIR
from data_loader import load_json, load_jsonl


class ResourceManager:

    def __init__(self):

        self.manifest = load_json(
            DATA_DIR / "units" / "manifest.json"
        )

        self.resources = {}

        for path in (DATA_DIR / "annotations").glob("*.jsonl"):

            self.resources[path.stem] = path

        self.cache = {}

    def list_resources(self):

        return sorted(self.resources.keys())

    def get_resource(self, resource_name):

        if resource_name not in self.resources:
            raise ValueError("Unknown NLP resource")

        if resource_name not in self.cache:

            self.cache[resource_name] = load_jsonl(
                self.resources[resource_name]
            )

        return self.cache[resource_name]

    def get_document_annotations(
        self, resource_name, document_id
    ):

        records = self.get_resource(resource_name)

        return [
            record for record in records
            if record.get("document_id") == document_id
        ]


if __name__ == "__main__":

    manager = ResourceManager()

    print("Available NLP resources:")

    for name in manager.list_resources():

        records = manager.get_resource(name)

        print(f"{name}: {len(records)} records")

    print(
        "\nTotal resources:",
        len(manager.list_resources())
    )

    print("\nResource manager working successfully")
