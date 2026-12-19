import fs from "node:fs";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import { answerGroundedQuestion, getKnowledgeCorpusCount } from "@/lib/ragEngine";

export const dynamic = "force-dynamic";

const DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b";
const GROQ_FALLBACK_MODELS = [
  "openai/gpt-oss-120b",
  "llama-3.3-70b-versatile",
  "qwen/qwen3-32b",
  "openai/gpt-oss-20b",
];

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
}

function readKeyFromLocalEnvFiles(varName: string): string {
  const candidates = [
    path.resolve(process.cwd(), ".env.local"),
    path.resolve(process.cwd(), ".env"),
    path.resolve(process.cwd(), "..", ".env.local"),
    path.resolve(process.cwd(), "..", ".env"),
  ];
  for (const p of candidates) {
    try {
      if (!fs.existsSync(p)) continue;
      const lines = fs.readFileSync(p, "utf8").split(/\r?\n/);
      for (const raw of lines) {
        const line = raw.trim();
        if (!line || line.startsWith("#")) continue;
        const eq = line.indexOf("=");
        if (eq === -1) continue;
        const k = line.slice(0, eq).trim();
        if (k === varName) {
          const val = line.slice(eq + 1).trim().replace(/^["']|["']$/g, "");
          if (val) return val;
        }
      }
    } catch {
      // Ignore read errors on serverless environments without parent fs access
    }
  }
  return "";
}

function resolveGroqConfig(): { apiKey: string; model: string; configured: boolean } {
  const rawKey = (process.env.GROQ_API_KEY || readKeyFromLocalEnvFiles("GROQ_API_KEY")).trim();
  const model = (process.env.GROQ_MODEL || readKeyFromLocalEnvFiles("GROQ_MODEL") || DEFAULT_GROQ_MODEL).trim();
  const isPlaceholder =
    !rawKey ||
    rawKey === "gsk_your_groq_api_key_here" ||
    rawKey.toLowerCase().includes("your_groq") ||
    rawKey.length < 12;
  return {
    apiKey: isPlaceholder ? "" : rawKey,
    model: model || DEFAULT_GROQ_MODEL,
    configured: !isPlaceholder,
  };
}

export async function GET() {
  const { configured, model } = resolveGroqConfig();
  return NextResponse.json({
    ok: true,
    llm_configured: configured,
    model,
    corpus_chunks: getKnowledgeCorpusCount(),
  });
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const query = String(body?.query ?? "").trim();
    if (!query) {
      return NextResponse.json({ error: "Please enter a question." }, { status: 400 });
    }

    const rawHistory: ChatMsg[] = Array.isArray(body?.history)
      ? body.history
          .filter(
            (m: any) =>
              m &&
              (m.role === "user" || m.role === "assistant") &&
              typeof m.content === "string" &&
              m.content.trim().length > 0
          )
          .slice(-6)
          .map((m: any) => ({ role: m.role, content: String(m.content).slice(0, 1200) }))
      : [];

    const rag = answerGroundedQuestion(query, 5);
    const { apiKey, model, configured } = resolveGroqConfig();

    // Anti-hallucination guardrail: refuse cleanly without invoking LLM on out-of-scope queries
    if (!rag.grounded) {
      return NextResponse.json({
        ...rag,
        engine: configured ? "groq-guardrail" : "bm25-guardrail",
        model: configured ? model : "bm25-guardrail",
        llm_configured: configured,
      });
    }

    // If Groq API key is not configured yet, return verified extractive BM25 grounded answer
    if (!configured) {
      return NextResponse.json({
        ...rag,
        engine: "bm25-extractive",
        model: "bm25-k1.5-b0.75",
        llm_configured: false,
      });
    }

    const contextBlock = rag.sources
      .map((s, idx) => `[${idx + 1}] (${s.source} · ${s.section} | relevance ${Math.round(s.relevance * 100)}%):\n${s.excerpt}`)
      .join("\n\n");

    const systemPrompt = [
      "You are the official AI Project Assistant for 'EL Klam 3la eh (الكلام على إيه)' — Option 1 MENA Cross-Lingual Code-Switching Analyzer (Arabic · English · Franco/Arabizi) built at Alexandria National University.",
      "STRICT GROUNDING RULES:",
      "1. Answer ONLY using facts, metrics, file paths, and architecture details present in the Retrieved Documentation passages [1]..[N] below (and prior verified turns in this conversation).",
      "2. Cite exact sources inline like [1], [2]. Never invent numbers, datasets, model capabilities, or external facts.",
      "3. Language & terminology matching: if the user asks in Arabic (MSA or Egyptian Arabic), reply clearly in natural, fluent Egyptian/Academic Arabic. IMPORTANT Arabic phrasing rules: translate 'Project/Defense summary' as 'ملخص المشروع للمناقشة' (NEVER 'مستوى الدفاع'), explain Model 2 accurately as 'نموذجان منفصلان: أحدهما للـ LID والآخر للـ Sentiment' (NEVER 'منفصل لكل لغة'), and keep technical names/numbers exact (e.g., `AraBERTv02-Large-Twitter`, `WordCharCNN`, `0.7077`).",
      "4. Clean Markdown formatting: use clean headings (`### العنوان` WITHOUT putting `**` inside headings), crisp bullet lists (`- `), backticks around code/dataset/token examples (`` `b7b -> بحب` ``), and clean Markdown tables when comparing models. Do NOT use `---` horizontal rules everywhere or wrap headings in `**...**`.",
      "5. If the retrieved passages do not contain enough evidence to answer a specific detail, explicitly say what documentation covers instead of guessing.",
      "",
      "=== RETRIEVED DOCUMENTATION PASSAGES ===",
      contextBlock,
    ].join("\n");

    try {
      const candidates = Array.from(new Set([model, ...GROQ_FALLBACK_MODELS]));
      let usedModel = model;
      let groqRes: Response | null = null;
      let errText = "";

      for (const candidate of candidates) {
        usedModel = candidate;
        try {
          const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${apiKey}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              model: candidate,
              temperature: 0.2,
              max_tokens: 2000,
              messages: [
                { role: "system", content: systemPrompt },
                ...rawHistory,
                { role: "user", content: query },
              ],
            }),
            signal: AbortSignal.timeout(15000),
          });
          if (res.ok) {
            groqRes = res;
            break;
          }
          errText = await res.text().catch(() => `HTTP ${res.status}`);
          if (res.status === 401 || res.status === 403) {
            groqRes = res;
            break;
          }
        } catch (modelErr: unknown) {
          errText = modelErr instanceof Error ? modelErr.message : String(modelErr);
        }
      }

      if (!groqRes || !groqRes.ok) {
        return NextResponse.json({
          ...rag,
          engine: "bm25-fallback",
          model: usedModel,
          llm_configured: true,
          fallback_reason: `Groq API error (${groqRes?.status ?? 500}): ${errText.slice(0, 160)}`,
        });
      }

      const data = await groqRes.json();
      const llmText = String(data?.choices?.[0]?.message?.content ?? "").trim();
      if (!llmText) {
        return NextResponse.json({
          ...rag,
          engine: "bm25-fallback",
          model: usedModel,
          llm_configured: true,
          fallback_reason: "Empty completion returned by Groq API.",
        });
      }

      return NextResponse.json({
        ...rag,
        grounded_answer: llmText,
        engine: "groq-llm+rag",
        model: usedModel,
        llm_configured: true,
      });
    } catch (err) {
      return NextResponse.json({
        ...rag,
        engine: "bm25-fallback",
        model,
        llm_configured: true,
        fallback_reason: `Groq request failed: ${String(err).slice(0, 140)}`,
      });
    }
  } catch (err) {
    return NextResponse.json({ error: String(err) }, { status: 500 });
  }
}
