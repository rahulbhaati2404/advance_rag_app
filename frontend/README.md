# Frontend

Static frontend for the Advance RAG App.

## Run

```powershell
cd frontend
node server.js
```

Open `http://127.0.0.1:5173/`.

## API

- Ingest: `POST http://127.0.0.1:8000/api/v1/ingest`
- Stream chat: `POST http://127.0.0.1:8000/api/v1/stream?query=...`

You can change the API base URL from the UI if your backend runs elsewhere.

## Server config

You can override the server without editing code:

- `PORT` controls the listen port
- `HOST` controls the bind address
- `PUBLIC_URL` controls the URL shown in the startup log
- `API_BASE_URL` sets the default backend URL used by the frontend input

Example:

```powershell
$env:PORT="3000"; $env:HOST="0.0.0.0"; node server.js
```
