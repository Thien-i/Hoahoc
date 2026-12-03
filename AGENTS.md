# AGENTS.md

## What this is
A Vietnamese chemistry-learning website. It is one large static page plus a Netlify Server backend that powers the built-in AI tutor ("Trợ lý học hoá").

## Layout
- `public/index.html`: the whole frontend (about 6,000 lines, Tailwind CDN, inline `<script>` blocks, no build step). The AI assistant UI is near the end of the file: the `#aiLauncher` button, the `<dialog id="aiDialog">`, and an IIFE that starts with `const by = id => document.getElementById(id)`. The inline entry point is `#assistInlineOpen` in the "Góc học tập" panel `#studyAssistant`.
- `netlify/server/index.ts`: the Netlify Server that handles `/api/*`, including config, chat, voice and projects. This is the only backend. Don't add a framework or template, because a framework's catch-all function would take traffic from the server.
- `db/schema.ts` and `db/index.ts`: the Drizzle schema (`projects`, `project_notes`) and the client (`drizzle-orm/netlify-db`).
- `netlify/database/migrations/`: generated migrations. Never edit an applied migration. Change the schema, then run `npx drizzle-kit generate --name <slug>`.

## Conventions and decisions
- All user-facing text is in Vietnamese.
- The AI runs through Netlify AI Gateway with zero-config SDK constructors (`new GoogleGenAI({})`, `new Anthropic()`, `new OpenAI()`). Never add API keys. Only use model IDs from the gateway's supported list. The model list lives in `MODELS` in the server.
- Chat protocol: the client sends `stream: true` and the server replies with NDJSON events: `start`, `status`, `delta {text}`, `ping`, `done {sources}`, `error {error}`. Without `stream`, the server returns `{answer, sources}`. The client also accepts that JSON form, so it stays compatible with a custom "máy chủ riêng" that a user configures in the settings sheet.
- Web search uses Gemini Google Search grounding. For Claude or GPT models, the server first runs a Gemini grounded research call and injects the findings and sources into the system prompt.
- Voice transcription sends the recorded audio inline to Gemini (`HELPER_MODEL`).
- Assistant answers are rendered with a small built-in Markdown renderer (`renderMarkdown`) that escapes all HTML first. Don't switch to `innerHTML` with raw model output. The system prompt asks for Unicode sub/superscripts instead of LaTeX.
- Rate limiting is an in-memory, per-instance sliding window. It is a best-effort cache, not durable.
- Netlify Server responses must send headers within 20 s, so chat always streams. Keep long AI calls inside the stream.
