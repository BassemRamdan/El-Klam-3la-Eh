# EL Klam 3la eh · Web Platform (`web/`)

Interactive Next.js 15 + Tailwind CSS evaluation dashboard, live 3-model code-switching studio, and Groq LLM + BM25 RAG project agent (`AraBERTv02-Large-Twitter`, Joint Multitask + Dialect Head, and Pure PyTorch Scratch Transformer).

## Local Development

```bash
npm install
cp .env.local.example .env.local   # optional: add GROQ_API_KEY & GROQ_MODEL=openai/gpt-oss-120b
npm run dev
```

* **Real PyTorch 3-Model Inference (Optional):** Start `python -m src.inference.api_server` from the repo root (port `8000`) and set `INFERENCE_API_URL=http://127.0.0.1:8000`. Otherwise `/api/analyze` automatically uses the built-in serverless analyzer (`9,602`-entry Arabizi lexicon + `ArSarcasm_v2` TF-IDF weights).
* **Groq LLM + RAG Agent (Bonus 5.2):** Set `GROQ_API_KEY` and `GROQ_MODEL=openai/gpt-oss-120b` in `.env.local` (or root `.env`). Without a key, `/api/rag` automatically falls back to grounded extractive BM25 over the 13 repository sections.

## Deploy on Vercel

1. Import the GitHub repository in Vercel and set **Root Directory** to `web`.
2. Add optional `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-120b`, and `INFERENCE_API_URL` in Environment Variables.
3. Deploy — `npm run build` compiles with zero extra configuration.
