import json
import os
import time
import tempfile

from pathlib import Path
from copy import deepcopy
from uuid import uuid4

from config import DATA_DIR, WORKSPACE_DIR
from data_loader import load_json
from access_control import AccessControl


class WorkspaceManager:

    # ==========================================
    # INITIALIZE WORKSPACE
    # ==========================================

    def __init__(self, filename="story_state.json"):

        WORKSPACE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.path = WORKSPACE_DIR / filename

        self.access = AccessControl()

        if self.path.exists():

            self.state = load_json(self.path)

        else:

            self.state = load_json(
                DATA_DIR
                / "story"
                / "initial_workspace.json"
            )

            self.state["event_cursor"] = 0
            self.state["processed_events"] = []
            self.state["processed_deliveries"] = []
            self.state["milestones"] = []

            self.save()

    # ==========================================
    # ATOMIC PERSISTENCE WITH BOUNDED RETRIES
    # ==========================================

    def save(self):

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=self.path.stem + ".",
                suffix=".tmp",
                delete=False
            ) as file:

                temporary = Path(file.name)

                json.dump(
                    self.state,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

                file.flush()

                os.fsync(file.fileno())

            # Retry temporary Windows file locks.

            max_attempts = 8

            for attempt in range(max_attempts):

                try:

                    os.replace(
                        temporary,
                        self.path
                    )

                    return

                except PermissionError:

                    if attempt == max_attempts - 1:

                        raise

                    delay = min(
                        0.2 * (2 ** attempt),
                        2.0
                    )

                    print(
                        "Workspace temporarily locked. "
                        f"Retrying in {delay:.1f} seconds..."
                    )

                    time.sleep(delay)

        finally:

            if temporary is not None:

                try:

                    temporary.unlink(
                        missing_ok=True
                    )

                except OSError:

                    pass

    # ==========================================
    # SIMULATED CLOCK
    # ==========================================

    def get_clock(self):

        return self.state["clock"]

    # ==========================================
    # AUTHORIZED ACTOR CONTEXT
    # ==========================================

    def get_actor_context(self, actor_id):

        actor = self.access.get_actor(actor_id)

        context = {
            "actor_id": actor_id,
            "matter": actor["matter"],
            "clock": self.get_clock()
        }

        collections = [
            "tasks",
            "calendar",
            "memory_records",
            "artifact_records"
        ]

        for collection in collections:

            context[collection] = deepcopy([
                record

                for record in self.state.get(
                    collection, []
                )

                if self.access.can_access(
                    actor_id,
                    record
                )
            ])

        return context


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    filename = (
        f"workspace_test_{uuid4().hex}.json"
    )

    manager = WorkspaceManager(filename)

    print("Workspace file:", manager.path)

    print(
        "Simulated clock:",
        manager.get_clock()
    )

    for actor in (
        "nisha",
        "meera",
        "farah"
    ):

        context = manager.get_actor_context(
            actor
        )

        print("\nActor:", actor)

        for collection in (
            "tasks",
            "calendar",
            "memory_records",
            "artifact_records"
        ):

            print(
                collection,
                ":",
                len(context[collection])
            )

    # Explicitly save and reload persistent state.

    manager.save()

    restored = WorkspaceManager(filename)

    assert restored.state == manager.state

    print("\nPASS: Persistent state restored")

    meera = restored.get_actor_context(
        "meera"
    )

    assert not meera["memory_records"]

    assert not meera["artifact_records"]

    print("PASS: Restricted context protected")

    print("\nWorkspace tests completed")