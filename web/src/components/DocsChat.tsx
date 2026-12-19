"use client";

import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { BookOpenCheck, Bot, ChevronDown, ChevronUp, Cpu, Send, ShieldAlert, ShieldCheck, Sparkles, Trash2 } from "lucide-react";
import { AgentMarkdown } from "./AgentMarkdown";
import { SectionTitle } from "./ui";
import { SpotlightCard } from "./ui21st";

interface Source {
  id: string;
  source: string;
  section: string;
  relevance: number;
  raw_bm25?: number;
  matched_terms?: string[];
  excerpt: string;
}

interface RetrievalTrace {
  algorithm: string;
  corpus_chunks: number;
  query_tokens: string[];
  expanded_tokens: string[];
  top_confidence: number;
}

interface Turn {
  id: string;
  q: string;
  grounded: boolean;
  grounded_answer: string;
  engine?: string;
  model?: string;
  fallback_reason?: string;
  retrieval_trace?: RetrievalTrace;
  sources: Source[];
}

const PRESET_CATEGORIES = [
  { tag: "Project Agent", q: "اشرحلي فكرة المشروع كله من M1 لـ M5 عشان المناقشة" },
  { tag: "Model 3", q: "Which model is best on Franco and Egyptian text and why?" },
  { tag: "Sentiment Jump", q: "ايه اللي رفع دقة الـ Sentiment من 59% لـ 70.8% مع AraBERTv02-Large؟" },
  { tag: "App Usage", q: "How do I upload a batch CSV or connect the real PyTorch API?" },
  { tag: "M1 Norm", q: "How does M1 normalization handle b7b and 3ayez?" },
  { tag: "Guardrail Test", q: "Who won the 2022 World Cup final?" },
];

export function DocsChat() {
  const [q, setQ] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [openTrace, setOpenTrace] = useState<Record<string, boolean>>({});
  const [agentStatus, setAgentStatus] = useState<{
    llm_configured: boolean;
    model: string;
    corpus_chunks: number;
  } | null>(null);

  useEffect(() => {
    fetch("/api/rag")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setAgentStatus(d))
      .catch(() => null);
  }, []);

  async function ask(question: string) {
    const clean = question.trim();
    if (!clean) return;
    setBusy(true);
    try {
      // Pass recent chronological chat memory so Groq acts as a true multi-turn project agent
      const history = [...turns]
        .reverse()
        .slice(-3)
        .flatMap((t) => [
          { role: "user" as const, content: t.q },
          { role: "assistant" as const, content: t.grounded_answer },
        ]);

      const r = await fetch("/api/rag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: clean, history }),
      });
      const j = await r.json();
      const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      setTurns((t) => [
        {
          id: turnId,
          q: clean,
          grounded: Boolean(j.grounded ?? (j.sources?.length > 0)),
          grounded_answer: j.grounded_answer ?? "",
          engine: j.engine,
          model: j.model,
          fallback_reason: j.fallback_reason,
          retrieval_trace: j.retrieval_trace,
          sources: j.sources ?? [],
        },
        ...t,
      ]);
      if (typeof j.llm_configured === "boolean") {
        setAgentStatus((prev) => ({
          llm_configured: j.llm_configured,
          model: j.model ?? prev?.model ?? "openai/gpt-oss-120b",
          corpus_chunks: j.retrieval_trace?.corpus_chunks ?? prev?.corpus_chunks ?? 13,
        }));
      }
      setOpenTrace((prev) => ({ ...prev, [turnId]: true }));
      setQ("");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    ask(PRESET_CATEGORIES[1].q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const llmLive = Boolean(agentStatus?.llm_configured);

  return (
    <section id="docs" className="scroll-mt-24">
      <SectionTitle
        eyebrow="Bonus 5.2 · Groq LLM + RAG Agent"
        title="Ask the EL Klam 3la eh AI Project Agent"
        subtitle="Multi-turn Groq LLM grounded over our 13-section BM25 project knowledge base (Arabic · English · Franco). Every response enforces citation verification and refuses out-of-scope questions without hallucinating."
      />

      <SpotlightCard borderBeam hover={false} className="space-y-5 !p-5 sm:!p-6">
        {/* Live Agent Engine & Retrieval Capabilities Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink-900/10 pb-3 text-[11px] font-bold">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 ${
                llmLive ? "bg-sage-500 text-white" : "bg-clay-100 text-clay-600"
              }`}
            >
              <Bot className="h-3.5 w-3.5" />
              {llmLive
                ? `Groq LLM + RAG Active (${agentStatus?.model})`
                : "BM25 Extractive Mode · Add GROQ_API_KEY in .env to enable Groq Agent"}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sage-500/12 px-2.5 py-1 text-sage-600">
              <Cpu className="h-3.5 w-3.5" /> BM25 ({agentStatus?.corpus_chunks ?? 13} Repo Doc Sections)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-ink-900/8 px-2.5 py-1 text-ink-800">
              <ShieldCheck className="h-3.5 w-3.5 text-sage-500" /> Anti-Hallucination Guardrail
            </span>
          </div>
          {turns.length > 0 && (
            <button
              type="button"
              onClick={() => setTurns([])}
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold text-ink-500 transition hover:bg-sand-200 hover:text-ink-900"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear chat ({turns.length})
            </button>
          )}
        </div>

        {/* Categorized Defense & App Prompts */}
        <div>
          <div className="mb-2 font-mono text-[10px] font-bold uppercase tracking-wider text-ink-500">
            Example Q&amp;A &amp; Agent Prompts (Arabic · English · Guardrail Test)
          </div>
          <div className="flex flex-wrap gap-2">
            {PRESET_CATEGORIES.map((item) => {
              const isGuard = item.tag.includes("Guardrail");
              return (
                <button
                  key={item.q}
                  type="button"
                  onClick={() => ask(item.q)}
                  dir="auto"
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                    isGuard
                      ? "border-clay-400/50 bg-clay-100/70 text-clay-600 hover:bg-clay-100"
                      : "border-ink-900/12 bg-white/90 text-ink-800 hover:border-sage-500 hover:bg-sage-200/35"
                  }`}
                >
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-extrabold uppercase ${
                      isGuard ? "bg-clay-500 text-white" : "bg-ink-900/10 text-ink-900"
                    }`}
                  >
                    {item.tag}
                  </span>
                  <span>{item.q}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Chat Input Bar */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(q);
          }}
          className="flex flex-col gap-2.5 rounded-2xl border border-ink-900/15 bg-white p-2 shadow-inner sm:flex-row sm:items-center"
        >
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            dir="auto"
            aria-label="Ask the EL Klam 3la eh project agent"
            placeholder="اسأل الشات بوت عن أي حاجة في المشروع أو اسأل بالإنجليزي… (multi-turn Groq + RAG)"
            className="flex-1 bg-transparent px-3 py-2 text-sm font-medium text-ink-900 outline-none"
          />
          <motion.button
            whileTap={{ scale: 0.96 }}
            type="submit"
            disabled={busy}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-ink-900 px-5 py-2.5 text-sm font-bold text-white shadow-md transition hover:bg-sage-500 disabled:opacity-60"
          >
            <Send className="h-4 w-4 text-sage-300" />
            {busy ? "Thinking…" : "Ask Agent"}
          </motion.button>
        </form>

        {/* Multi-Turn Grounded Agent Feed */}
        <AnimatePresence initial={false}>
          {turns.map((t) => {
            const traceOpen = Boolean(openTrace[t.id]);
            const isGroq = t.engine === "groq-llm+rag";
            return (
              <motion.div
                key={t.id}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="space-y-3 rounded-2xl border border-ink-900/12 bg-white/85 p-4 shadow-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink-900/8 pb-2.5">
                  <div className="flex items-center gap-2 text-sm font-extrabold text-ink-900" dir="auto">
                    <BookOpenCheck className="h-4 w-4 shrink-0 text-sage-500" />
                    <span>{t.q}</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {t.engine && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-ink-900/8 px-2 py-0.5 font-mono text-[10px] font-bold text-ink-700">
                        {isGroq && <Sparkles className="h-3 w-3 text-sage-500" />}
                        {t.engine}
                      </span>
                    )}
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[10px] font-extrabold uppercase ${
                        t.grounded ? "bg-sage-500/15 text-sage-600" : "bg-clay-100 text-clay-600"
                      }`}
                    >
                      {t.grounded ? <ShieldCheck className="h-3 w-3" /> : <ShieldAlert className="h-3 w-3" />}
                      {t.grounded
                        ? `Grounded · ${Math.round((t.retrieval_trace?.top_confidence ?? 0) * 100)}% top match`
                        : "Out-of-Scope Refusal"}
                    </span>
                  </div>
                </div>

                {t.fallback_reason && (
                  <div className="rounded-lg border border-clay-400/40 bg-clay-100/70 px-3 py-1.5 font-mono text-[11px] text-clay-600">
                    {t.fallback_reason}
                  </div>
                )}

                <div
                  dir="auto"
                  className={`rounded-xl border-s-4 px-4 py-3.5 text-sm leading-relaxed ${
                    t.grounded
                      ? "border-sage-500 bg-sage-200/20 text-ink-900"
                      : "border-clay-500 bg-clay-100/75 text-clay-600 font-semibold"
                  }`}
                >
                  <AgentMarkdown content={t.grounded_answer} />
                </div>

                <div>
                  <button
                    type="button"
                    onClick={() => setOpenTrace((p) => ({ ...p, [t.id]: !p[t.id] }))}
                    className="inline-flex items-center gap-1.5 font-mono text-[11px] font-bold text-ink-500 transition hover:text-ink-900"
                  >
                    {traceOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                    {traceOpen ? "Hide Retrieval Pipeline Trace" : `Inspect Retrieval Pipeline (${t.sources.length} chunks)`}
                  </button>

                  {traceOpen && (
                    <div className="mt-2.5 space-y-2.5">
                      {t.retrieval_trace && (
                        <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-ink-900/10 bg-sand-100 px-3 py-2 font-mono text-[10px] text-ink-700">
                          <span className="font-bold text-ink-900">Pipeline Tokens:</span>
                          {(t.retrieval_trace.expanded_tokens.length
                            ? t.retrieval_trace.expanded_tokens
                            : t.retrieval_trace.query_tokens
                          ).map((tok) => (
                            <span key={tok} className="rounded bg-white px-1.5 py-0.5 text-sage-600 border border-ink-900/10">
                              {tok}
                            </span>
                          ))}
                        </div>
                      )}

                      {t.sources.map((s, i) => (
                        <div key={s.id} className="rounded-xl border border-ink-900/10 bg-sand-100/70 p-3 text-xs">
                          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono font-bold text-sage-600">
                              [{i + 1}] {s.source} · {s.section}
                            </span>
                            <div className="flex items-center gap-2">
                              <div className="h-1.5 w-16 overflow-hidden rounded-full bg-sand-300">
                                <div
                                  className="h-full rounded-full bg-sage-500"
                                  style={{ width: `${Math.min(100, Math.round(s.relevance * 100))}%` }}
                                />
                              </div>
                              <span className="font-mono text-[10px] font-bold text-ink-700">
                                {Math.round(s.relevance * 100)}%
                              </span>
                            </div>
                          </div>
                          {s.matched_terms && s.matched_terms.length > 0 && (
                            <div className="mb-1.5 flex flex-wrap gap-1">
                              {s.matched_terms.map((mt) => (
                                <span
                                  key={mt}
                                  className="rounded bg-white px-1.5 py-0.5 font-mono text-[9px] font-bold text-clay-500 border border-clay-200"
                                >
                                  match:{mt}
                                </span>
                              ))}
                            </div>
                          )}
                          <p className="leading-relaxed text-ink-700">{s.excerpt}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </motion.div>
            );
          })}
        </AnimatePresence>
      </SpotlightCard>
    </section>
  );
}
