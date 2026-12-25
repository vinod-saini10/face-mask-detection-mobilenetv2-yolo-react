"""Short backend start command.

From inside the backend folder:

    python run.py

Starts the FastAPI service on http://127.0.0.1:8000
(Swagger docs at http://127.0.0.1:8000/docs).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000)
