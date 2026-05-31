# Frontend

Static frontend for the Advance RAG App.

## Run

```powershell
cd frontend
python -m http.server 5173
```

Open `http://127.0.0.1:5173/`.

## API

- Ingest: `POST http://127.0.0.1:8000/api/v1/ingest`
- Stream chat: `POST http://127.0.0.1:8000/api/v1/stream?query=...`

You can change the API base URL from the UI if your backend runs elsewhere.
