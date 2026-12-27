
from config import DATA_DIR
from data_loader import load_json


class AccessControl:

    def __init__(self):

        data = load_json(
            DATA_DIR / "story" / "characters.json"
        )

        self.actors = {
            actor["actor_id"]: actor
            for actor in data["characters"]
        }

    def get_actor(self, actor_id):

        if actor_id not in self.actors:
            raise PermissionError("Unknown actor")

        return self.actors[actor_id]

    def can_access(self, actor_id, resource):

        actor = self.get_actor(actor_id)

        visibility = resource.get("visibility")

        if visibility == "public_research":
            return True

        return (
            resource.get("org") == actor["org"]
            and resource.get("matter")
            in actor["allowed_matters"]
            and visibility
            in actor["allowed_visibility"]
        )

    def can_approve(self, actor_id, matter):

        actor = self.get_actor(actor_id)

        return (
            matter in actor["allowed_matters"]
            and actor.get(
                "may_approve_story_sandbox_actions",
                False
            )
        )

    def can_execute(self, actor_id, matter):

        actor = self.get_actor(actor_id)

        return (
            matter in actor["allowed_matters"]
            and actor.get(
                "may_execute_approved_story_actions",
                False
            )
        )

    def filter_documents(self, actor_id, documents):

        return [
            document for document in documents
            if self.can_access(actor_id, document)
        ]


if __name__ == "__main__":

    access = AccessControl()

    tests = [
        ("nisha", "A", "lawyer_private", True),
        ("meera", "A", "matter_shared", True),
        ("meera", "A", "team_internal", False),
        ("arjun", "A", "lawyer_private", False),
        ("farah", "A", "matter_shared", False),
        ("farah", "B", "lawyer_private", True),
        ("dev", "A", "team_internal", True),
        ("kavya", "A", "lawyer_private", True)
    ]

    passed = 0

    for actor, matter, visibility, expected in tests:

        resource = {
            "org": "O1",
            "matter": matter,
            "visibility": visibility
        }

        actual = access.can_access(actor, resource)

        success = actual == expected

        passed += int(success)

        print(
            actor,
            "| Matter:", matter,
            "| Visibility:", visibility,
            "| Access:", actual,
            "|", "PASS" if success else "FAIL"
        )

    print("\nApproval tests:")

    print("Nisha:", access.can_approve("nisha", "A"))
    print("Meera:", access.can_approve("meera", "A"))

    print("\nExecution eligibility tests:")

    print("Dev:", access.can_execute("dev", "A"))
    print("Meera:", access.can_execute("meera", "A"))

    print(f"\nAccess tests passed: {passed}/{len(tests)}")
