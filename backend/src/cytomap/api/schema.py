"""Print the API description that the interface's TypeScript types are generated from."""

import json

from cytomap.api.app import create_app
from cytomap.project import Project

if __name__ == "__main__":
    print(json.dumps(create_app(Project(), "").openapi(), indent=2))
