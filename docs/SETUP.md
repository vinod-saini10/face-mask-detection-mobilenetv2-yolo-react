# Setup (Phase 1)

Requirements: Python 3.12, Node.js 18 or newer.

## Backend

Windows PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

Check: open `http://127.0.0.1:8000/health` — it should show `{"status":"ok"}`.

## Frontend

In a second terminal, from the project folder:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The dashboard shows both models as
"not available yet" until Phase 4-5 training produces real weights.

## Tests

From the project folder, with the virtual environment active:

```powershell
pip install PyYAML
python -m unittest discover -s tests -v
```

## Full ML dependencies

Only needed from Phase 2 onward:

```powershell
pip install -r requirements.txt
```

For a CUDA build of PyTorch, install it from pytorch.org first, then run
the command above.
