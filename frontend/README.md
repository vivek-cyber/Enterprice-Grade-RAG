# Frontend

React + TypeScript + Vite app for the Enterprise RAG project: a home page, a
chat page that shows the passages behind each answer, and an Architecture page
that explains the pipeline.

| Command | What it does |
| --- | --- |
| `npm install` | Install dependencies (Node 20+) |
| `npm run dev` | Development server; passes `/api` through to port 8000 |
| `npm run build` | Type-check and build into `dist/`, which the Python server serves |
| `npm run lint` | Lint with Oxlint |

Page text for the Architecture page lives in `src/content/architecture.ts`.
