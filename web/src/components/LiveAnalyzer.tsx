"use client";

import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, FileSpreadsheet, Sparkles, Wand2 } from "lucide-react";
import { Reveal, SectionTitle, sentStyle, tagStyle } from "./ui";
import { SpotlightCard } from "./ui21st";

interface ModelOut {
  tokens: string[];
  lid_tags: string[];
  normalized_text: string;
  sentiment: string | null;
  metadata?: Record<string, unknown>;
}

interface AnalyzeResponse {
  backend: string;
  raw_text: string;
  cleaned_text: string;
  normalized_text: string;
  raw_tokens: string[];
  normalized_tokens: string[];
  switch_points?: number;
  models: Record<string, ModelOut>;
  error?: string;
}

const MODELS = [
  { key: "all", label: "Compare all 3" },
  { key: "model1_scratch", label: "M1 · Scratch" },
  { key: "model2_xlmr_separate", label: "M2 · Separate AraBERT-Large" },
  { key: "model3_xlmr_multitask", label: "M3 · Multitask + Dialect" },
];

const MODEL_NAMES: Record<string, string> = {
  model1_scratch: "Model 1 · Scratch Transformer (LID only)",
  model2_xlmr_separate: "Model 2 · Separate AraBERTv02-Large-Twitter",
  model3_xlmr_multitask: "Model 3 · Joint Multitask (+ Dialect Head)",
};

const PRESETS = [
  "el movie كانت gamda gedan بصراحة!",
  "أنا 3ayez أروح ال mall مع my friends النهارده",
  "الخدمة بطيئة awi ومفيش signal خالص",
  "7abibi 5alas msh 3ayez 7aga mn el project ده",
  "فرحت جدا لما ال model جاب accuracy عالية!",
];

const PLACEHOLDERS = [
  "اكتب جملة عربي + إنجليزي + فرانكو… (مثال: el delivery كان سريع awi!)",
  "Try: أنا 3ayez أروح ال mall مع my friends النهارده",
  "Try: الخدمة في ال server بطيئة و مفيش signal",
];

const PIPELINE = ["Raw text", "Clean", "Normalize", "Tokenize", "LID tags", "Sentiment"];

function countSwitches(tags: string[]) {
  const langs = tags.filter((t) => t === "AR" || t === "EN");
  let n = 0;
  for (let i = 1; i < langs.length; i++) if (langs[i] !== langs[i - 1]) n++;
  return n;
}

function TokenRow({ tokens, tags }: { tokens: string[]; tags: string[] }) {
  return (
    <div className="flex flex-wrap gap-2" dir="auto">
      {tokens.map((tok, i) => (
        <motion.div
          key={`${tok}-${i}`}
          initial={{ opacity: 0, y: 12, scale: 0.9 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          transition={{ delay: i * 0.04, type: "spring", stiffness: 280, damping: 20 }}
          whileHover={{ y: -3, scale: 1.06 }}
          className="flex flex-col items-center rounded-xl border border-ink-900/10 bg-white/95 px-2.5 py-1.5 shadow-2xs"
        >
          <span className="text-sm font-bold text-ink-900">{tok}</span>
          <span className={`mt-1 rounded-md border px-1.5 py-0.5 text-[10px] font-extrabold ${tagStyle(tags[i] ?? "OTHER_NE")}`}>
            {tags[i] ?? "OTHER_NE"}
          </span>
        </motion.div>
      ))}
    </div>
  );
}

/** Animated radial ring showing AR vs EN token balance + code-switch density. */
function SwitchRing({ tags }: { tags: string[] }) {
  const ar = tags.filter((t) => t === "AR").length;
  const en = tags.filter((t) => t === "EN").length;
  const total = Math.max(1, ar + en);
  const arShare = ar / total;
  const r = 22;
  const c = 2 * Math.PI * r;
  return (
    <svg width="56" height="56" viewBox="0 0 56 56" className="shrink-0" aria-hidden="true">
      <circle cx="28" cy="28" r={r} fill="none" stroke="#DF5333" strokeOpacity="0.35" strokeWidth="6" />
      <motion.circle
        cx="28"
        cy="28"
        r={r}
        fill="none"
        stroke="#0B6E7D"
        strokeWidth="6"
        strokeLinecap="round"
        strokeDasharray={c}
        initial={{ strokeDashoffset: c }}
        animate={{ strokeDashoffset: c * (1 - arShare) }}
        transition={{ duration: 0.7, ease: "easeOut" }}
        transform="rotate(-90 28 28)"
      />
      <text x="28" y="31" textAnchor="middle" fontSize="10" fontWeight="800" fill="#131416" fontFamily="monospace">
        {Math.round(arShare * 100)}%
      </text>
    </svg>
  );
}

export function LiveAnalyzer() {
  const [text, setText] = useState(PRESETS[0]);
  const [phIdx, setPhIdx] = useState(0);
  const [modelKey, setModelKey] = useState("all");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [batch, setBatch] = useState<Array<{ text: string; res: AnalyzeResponse }>>([]);
  const [batchBusy, setBatchBusy] = useState(false);
  const [stage, setStage] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setPhIdx((i) => (i + 1) % PLACEHOLDERS.length), 3200);
    return () => clearInterval(id);
  }, []);

  async function call(t: string): Promise<AnalyzeResponse> {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: t }),
    });
    return r.json();
  }

  async function run(t: string) {
    if (!t.trim()) return;
    setLoading(true);
    setStage(0);
    const timer = setInterval(() => setStage((s) => Math.min(s + 1, PIPELINE.length - 1)), 130);
    try {
      setResult(await call(t));
    } finally {
      clearInterval(timer);
      setStage(PIPELINE.length - 1);
      setLoading(false);
    }
  }

  async function onUpload(file: File | null) {
    if (!file) return;
    const raw = await file.text();
    const lines = raw
      .split(/\r?\n/)
      .map((l) => l.replace(/^"|"$/g, "").trim())
      .filter(Boolean)
      .slice(0, 25);
    setBatchBusy(true);
    const out: Array<{ text: string; res: AnalyzeResponse }> = [];
    for (const l of lines) {
      out.push({ text: l, res: await call(l) });
      setBatch([...out]);
    }
    setBatchBusy(false);
  }

  useEffect(() => {
    run(PRESETS[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const visible =
    result && !result.error
      ? Object.entries(result.models ?? {}).filter(([k]) => modelKey === "all" || k === modelKey)
      : [];
  const realBackend = result?.backend === "pytorch-gpu-api";
  const firstTags = Object.values(result?.models ?? {})[0]?.lid_tags ?? [];
  const tokenDiffs =
    result && result.raw_tokens?.length === result.normalized_tokens?.length
      ? result.raw_tokens
          .map((rt, i) => ({ raw: rt, norm: result.normalized_tokens[i] }))
          .filter((pair) => pair.raw && pair.norm && pair.raw !== pair.norm)
      : [];

  return (
    <section id="demo" className="scroll-mt-24">
      <SectionTitle
        eyebrow="Interactive prompt studio"
        title="Analyze any mixed Arabic · English · Franco sentence"
        subtitle="Compare all 3 trained models side by side. Watch M1 normalize Arabizi, inspect token-level AR/EN/OTHER_NE switches, and score MENA sentiment live."
      />

      {/* BorderBeam Prompt Command Studio */}
      <SpotlightCard borderBeam hover={false} className="space-y-4 !p-5 sm:!p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {PRESETS.map((p) => {
              const active = text === p;
              return (
                <motion.button
                  key={p}
                  whileTap={{ scale: 0.96 }}
                  type="button"
                  onClick={() => {
                    setText(p);
                    run(p);
                  }}
                  dir="auto"
                  className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                    active
                      ? "border-sage-500 bg-sage-500/12 font-bold text-sage-600"
                      : "border-ink-900/10 bg-white/80 text-ink-700 hover:border-sage-500/50 hover:bg-sage-300/20"
                  }`}
                >
                  {p}
                </motion.button>
              );
            })}
          </div>
          {result && !result.error && (
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-mono text-[10px] font-bold ${
                realBackend ? "bg-sage-500/15 text-sage-600" : "bg-clay-100 text-clay-600"
              }`}
            >
              <CheckCircle2 className="h-3 w-3" />
              {realBackend ? "PyTorch 3-Model API Connected" : "Lightweight Fallback"}
            </span>
          )}
        </div>

        {/* Prompt Input Row */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            run(text);
          }}
          className="space-y-3"
        >
          <div className="relative flex flex-col gap-2.5 rounded-2xl border border-ink-900/15 bg-white/95 p-2 shadow-inner sm:flex-row sm:items-center">
            <div className="relative flex-1">
              <input
                value={text}
                onChange={(e) => setText(e.target.value)}
                dir="auto"
                aria-label="Code-switched sentence input"
                className="w-full bg-transparent px-3 py-2 text-sm font-medium text-ink-900 outline-none sm:text-base"
              />
              {!text && (
                <div className="pointer-events-none absolute inset-y-0 left-3 flex items-center text-xs text-ink-400 sm:text-sm">
                  <AnimatePresence mode="wait">
                    <motion.span
                      key={phIdx}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -6 }}
                      transition={{ duration: 0.28 }}
                    >
                      {PLACEHOLDERS[phIdx]}
                    </motion.span>
                  </AnimatePresence>
                </div>
              )}
            </div>

            <motion.button
              whileTap={{ scale: 0.96 }}
              whileHover={{ scale: 1.02 }}
              type="submit"
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-ink-900 px-5 py-2.5 text-sm font-bold text-sand-50 shadow-md transition hover:bg-sage-600 disabled:opacity-60"
            >
              <Wand2 className="h-4 w-4 text-sage-300" />
              {loading ? "Analyzing…" : "Analyze"}
            </motion.button>
          </div>

          {/* Segmented Control + Pipeline */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1 rounded-xl bg-sand-200/80 p-1">
              {MODELS.map((m) => {
                const on = modelKey === m.key;
                return (
                  <button
                    key={m.key}
                    type="button"
                    onClick={() => setModelKey(m.key)}
                    className={`relative rounded-lg px-3 py-1.5 text-xs font-bold transition ${
                      on ? "text-sand-50" : "text-ink-700 hover:text-ink-900"
                    }`}
                  >
                    {on && (
                      <motion.span
                        layoutId="studio-model-pill"
                        className="absolute inset-0 rounded-lg bg-ink-900 shadow-xs"
                        transition={{ type: "spring", stiffness: 380, damping: 28 }}
                      />
                    )}
                    <span className="relative">{m.label}</span>
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1 text-[10px] font-bold">
              {PIPELINE.map((s, i) => (
                <React.Fragment key={s}>
                  <motion.span
                    animate={{
                      backgroundColor: i <= stage ? "#0B6E7D" : "#EFECE4",
                      color: i <= stage ? "#FFFFFF" : "#6B7280",
                      scale: i === stage && loading ? 1.07 : 1,
                    }}
                    className="rounded-full px-2.5 py-0.5"
                  >
                    {s}
                  </motion.span>
                  {i < PIPELINE.length - 1 && <span className="text-ink-400">→</span>}
                </React.Fragment>
              ))}
            </div>
          </div>
        </form>
      </SpotlightCard>

      {result && !realBackend && !result.error && (
        <div className="mt-4 rounded-xl border border-ink-900/15 bg-sand-200 p-4 text-sm text-ink-800">
          <strong>Approximation mode:</strong> the PyTorch model server is not connected, so these results come from the
          rule-based M1 normalizer and a linear sentiment baseline, not from the trained AraBERTv02-Large or Scratch models. Start{" "}
          <code className="rounded bg-white/70 px-1">python -m src.inference.api_server</code> and set{" "}
          <code className="rounded bg-white/70 px-1">INFERENCE_API_URL</code> for real predictions.
        </div>
      )}
      {result?.error && (
        <div className="mt-4 rounded-xl border border-ink-900/20 bg-sand-200 p-4 text-sm">{result.error}</div>
      )}

      <AnimatePresence mode="wait">
        {result && !result.error && (
          <motion.div
            key={result.raw_text + modelKey}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="mt-5 space-y-4"
          >
            <div className="grid gap-4 md:grid-cols-3">
              <SpotlightCard spotlightColor="rgba(19, 20, 22, 0.08)">
                <div className="text-[11px] font-bold uppercase tracking-wider text-ink-500">1 · Cleaned</div>
                <p className="mt-2 text-sm font-semibold text-ink-900" dir="auto">{result.cleaned_text}</p>
              </SpotlightCard>
              <SpotlightCard spotlightColor="rgba(11, 110, 125, 0.14)">
                <div className="text-[11px] font-bold uppercase tracking-wider text-sage-600">2 · Normalized (M1)</div>
                <p className="mt-2 text-sm font-semibold text-ink-900" dir="auto">{result.normalized_text}</p>
                {tokenDiffs.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {tokenDiffs.map((d, idx) => (
                      <motion.span
                        key={`${d.raw}-${idx}`}
                        initial={{ opacity: 0, scale: 0.88 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ delay: idx * 0.06 }}
                        className="inline-flex items-center gap-1 rounded-full border border-sage-500/25 bg-white/90 px-2 py-0.5 text-[10px] font-bold"
                      >
                        <span className="font-mono text-clay-600 line-through decoration-clay-400/70">{d.raw}</span>
                        <span className="text-ink-400">→</span>
                        <span className="text-sage-600" dir="auto">{d.norm}</span>
                      </motion.span>
                    ))}
                  </div>
                )}
              </SpotlightCard>
              <SpotlightCard spotlightColor="rgba(223, 83, 51, 0.15)">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="text-[11px] font-bold uppercase tracking-wider text-clay-600">3 · Code-switching</div>
                    <p className="mt-1.5 text-3xl font-extrabold text-clay-600">
                      {countSwitches(firstTags)}
                      <span className="ml-2 text-xs font-semibold text-ink-500">switch pts</span>
                    </p>
                    <div className="mt-1 text-[10px] font-semibold text-ink-500">AR share gauge</div>
                  </div>
                  <SwitchRing tags={firstTags} />
                </div>
              </SpotlightCard>
            </div>

            <div className="grid gap-4">
              {visible.map(([key, m], idx) => (
                <motion.div
                  key={key}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: idx * 0.05, duration: 0.25 }}
                >
                  <SpotlightCard borderBeam={key === "model3_xlmr_multitask"}>
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-2 text-sm font-extrabold text-ink-900">
                        {key === "model3_xlmr_multitask" && <Sparkles className="h-4 w-4 text-sage-600" />}
                        {MODEL_NAMES[key] ?? key}
                      </span>
                      <span className={`rounded-full px-3 py-1 text-xs font-bold ${sentStyle(m.sentiment)}`}>
                        {m.sentiment ? `Sentiment: ${m.sentiment}` : "No sentiment head"}
                      </span>
                    </div>
                    <TokenRow tokens={m.tokens} tags={m.lid_tags} />
                  </SpotlightCard>
                </motion.div>
              ))}
            </div>

            <div className="flex flex-wrap gap-3 text-[11px] font-semibold">
              <span className={`rounded-md border px-2 py-1 ${tagStyle("AR")}`}>AR · Arabic script or Franco</span>
              <span className={`rounded-md border px-2 py-1 ${tagStyle("EN")}`}>EN · English</span>
              <span className={`rounded-md border px-2 py-1 ${tagStyle("OTHER_NE")}`}>OTHER_NE · punctuation, URL, user</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <Reveal className="mt-6">
        <SpotlightCard hover={false}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-sage-500/15 p-2.5 text-sage-600">
                <FileSpreadsheet className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-base font-bold text-ink-900">Batch mode — upload a .txt or .csv</h3>
                <p className="text-xs text-ink-500">One sentence per line, up to 25 lines, analyzed live through the same API.</p>
              </div>
            </div>
            <label className="cursor-pointer rounded-xl border border-dashed border-sage-500 bg-sage-300/20 px-4 py-2 text-sm font-semibold text-sage-600 transition hover:bg-sage-300/40">
              Choose file
              <input type="file" accept=".txt,.csv" className="hidden" onChange={(e) => onUpload(e.target.files?.[0] ?? null)} />
            </label>
          </div>
          {batchBusy && <div className="mt-3 text-xs font-semibold text-sage-600">Processing batch through 3 models…</div>}
          {batch.length > 0 && (
            <div className="scroll-thin mt-4 max-h-80 overflow-auto rounded-xl border border-ink-900/10 bg-white/85">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-sand-200 text-ink-700">
                  <tr>
                    <th className="p-2.5">Sentence</th>
                    <th className="p-2.5">Switch pts</th>
                    <th className="p-2.5">Sentiment (Model 3)</th>
                  </tr>
                </thead>
                <tbody>
                  {batch.map((b, i) => {
                    const m3 = b.res.models?.model3_xlmr_multitask;
                    return (
                      <tr key={i} className="border-t border-ink-900/5">
                        <td className="p-2.5 font-medium" dir="auto">{b.text}</td>
                        <td className="p-2.5 font-mono">{countSwitches(m3?.lid_tags ?? [])}</td>
                        <td className="p-2.5">
                          <span className={`rounded-full px-2 py-0.5 font-bold ${sentStyle(m3?.sentiment)}`}>
                            {m3?.sentiment ?? "—"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </SpotlightCard>
      </Reveal>
    </section>
  );
}
