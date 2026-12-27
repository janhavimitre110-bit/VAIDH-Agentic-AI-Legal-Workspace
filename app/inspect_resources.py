
import json
from resource_manager import ResourceManager


manager = ResourceManager()

for name in manager.list_resources():

    records = manager.get_resource(name)

    print("\n" + "=" * 60)
    print("Resource:", name)
    print("Total records:", len(records))

    if records:

        sample = records[0]

        print("Available fields:")
        print(list(sample.keys()))

        print("\nSample record:")

        print(
            json.dumps(
                sample,
                indent=2,
                ensure_ascii=False
            )[:1200]
        )

print("\nResource inspection completed")
