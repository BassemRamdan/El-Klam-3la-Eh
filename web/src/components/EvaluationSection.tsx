"use client";

import React, { useState } from "react";
import { MetricBar, SectionTitle, tagStyle } from "./ui";
import { SpotlightCard } from "./ui21st";
import { ConfusionMatrixCard, GroupedBarChart } from "./InteractiveCharts";

const fmt = (v: any) => (typeof v === "number" ? v.toFixed(4) : String(v ?? "—"));

export function EvaluationSection({ data }: { data: any }) {
  const comp: any[] = data?.model_comparison ?? [];
  const md = data?.model_details ?? {};
  const abl: any[] = data?.ablations ?? [];
  const sub: any[] = data?.subword_stats ?? [];
  const sw: any[] = data?.switch_point_analysis ?? [];
  const sc: any[] = data?.script_error_analysis ?? [];
  const dial: any[] = data?.dialect_error_analysis ?? [];
  const samples: any[] = data?.sample_explorer ?? [];
  const [filter, setFilter] = useState<"all" | "both_test" | "lid_franco_test">("all");
  const shown = samples.filter((s) => filter === "all" || s.split === filter).slice(0, 12);

  const short = (m: string) => m.replace(/^Model (\d): /, "M$1 · ");

  const subCategories = Array.from(new Set(sub.map((r) => r.category)));
  const subGroups = subCategories.map((cat) => {
    const prim = sub.find((r) => r.category === cat && !r.backbone.includes("multilingual-cased"));
    const mb = sub.find((r) => r.category === cat && r.backbone.includes("multilingual-cased"));
    return {
      category: cat.replace("Franco ", "Fr. "),
      values: [
        { label: "AraBERTv02-Large subwords/word", value: Number(prim?.mean_subwords ?? 0), color: "#0B6E7D" },
        { label: "mBERT subwords/word", value: Number(mb?.mean_subwords ?? 0), color: "#DF5333" },
      ],
    };
  });

  const dialects = ["egypt", "gulf", "levant", "msa"];
  const dialectGroups = dialects.map((d) => {
    const m2 = dial.find((r) => r.dialect === d && r.model.includes("Model 2"));
    const m3 = dial.find((r) => r.dialect === d && r.model.includes("Model 3"));
    return {
      category: d.toUpperCase(),
      values: [
        { label: "M2 Separate Acc", value: Number(m2?.accuracy ?? 0), color: "#131416" },
        { label: "M3 Multitask Acc", value: Number(m3?.accuracy ?? 0), color: "#0B6E7D" },
      ],
    };
  });

  const parseLeadNum = (v: unknown) => {
    const n = parseFloat(String(v ?? "").split("±")[0].trim());
    return Number.isFinite(n) ? n : 0;
  };
  const ablGroups = abl
    .filter((r) => !String(r.experiment ?? "").includes("±") && parseLeadNum(r.test_macro_f1) > 0)
    .map((r, i) => ({
      category: `Cfg ${i + 1}`,
      values: [
        { label: "Test Macro-F1", value: parseLeadNum(r.test_macro_f1), color: "#0B6E7D" },
        { label: "Franco F1", value: parseLeadNum(r.franco_macro_f1), color: "#DF5333" },
      ],
    }));

  const matrices = [
    { title: "M1 · Scratch LID Test", block: md.scratch?.lid_test },
    { title: "M2 · AraBERTv02-Large LID Test", block: md.hf?.lid_test },
    { title: "M3 · Multitask LID Test", block: md.mt?.lid_test },
    { title: "M3 · Multitask Franco Test", block: md.mt?.lid_franco_test },
    { title: "M2 · Separate Sentiment Test", block: md.hf?.sent_test },
    { title: "M3 · Multitask Sentiment Test", block: md.mt?.sent_test },
  ].filter((m) => m.block);

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="Evaluation & ablations"
        title="Models 1–3 Benchmark, Heatmaps & Error Analysis"
        subtitle="Token-level Macro-F1 for Language ID and Macro-F1 for Sentiment across held-out test splits, plus controlled WordCharCNN & Subword ablations."
      />

      {/* Metric Bars Summary */}
      <div className="grid gap-4 lg:grid-cols-3">
        {[
          ["LID test macro-F1", "lid_test_macro_f1"],
          ["Franco test macro-F1", "franco_test_macro_f1"],
        ].map(([label, key]) => (
          <SpotlightCard key={key} hover={false} className="space-y-3">
            <h3 className="text-sm font-extrabold text-ink-900">{label}</h3>
            {comp.map((r, i) =>
              typeof r[key] === "number" ? (
                <MetricBar key={r.model} label={short(r.model)} value={r[key]} tone={i === 0 ? "clay" : i === 1 ? "slate" : "teal"} />
              ) : null
            )}
          </SpotlightCard>
        ))}
        <SpotlightCard hover={false} className="space-y-3">
          <h3 className="text-sm font-extrabold text-ink-900">Sentiment test macro-F1</h3>
          <MetricBar label="TF-IDF + LogReg baseline" value={data?.eda?.sentiment_sanity_benchmark?.tfidf_logreg?.macro_f1 ?? 0.5351} tone="clay" />
          {comp.map((r, i) =>
            typeof r.sent_test_macro_f1 === "number" ? (
              <MetricBar key={r.model} label={short(r.model)} value={r.sent_test_macro_f1} tone={i === 1 ? "slate" : "teal"} />
            ) : null
          )}
        </SpotlightCard>
      </div>

      {/* Interactive Confusion Matrix Heatmaps */}
      <div>
        <h3 className="mb-3 text-sm font-extrabold uppercase tracking-wider text-ink-500">
          Interactive Confusion Matrices (Hover any cell)
        </h3>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {matrices.map((m) => (
            <ConfusionMatrixCard key={m.title} title={m.title} block={m.block} />
          ))}
        </div>
      </div>

      {/* Full Sec 4.6 Table */}
      <SpotlightCard hover={false}>
        <h3 className="mb-2 text-sm font-extrabold text-ink-900">Models 1–3 Quantitative Comparison Table (Sec. 4.6)</h3>
        <div className="scroll-thin overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-sand-200 text-ink-700">
              <tr>
                <th className="p-2">Model</th>
                <th className="p-2">LID F1</th>
                <th className="p-2">Franco F1</th>
                <th className="p-2">Both LID F1</th>
                <th className="p-2">Sent Acc</th>
                <th className="p-2">Sent Macro-F1</th>
                <th className="p-2">Trainable Params</th>
                <th className="p-2">Train Time</th>
              </tr>
            </thead>
            <tbody>
              {comp.map((r) => (
                <tr key={r.model} className="border-t border-ink-900/5">
                  <td className="p-2 font-semibold">{r.model}</td>
                  <td className="p-2 font-mono">{fmt(r.lid_test_macro_f1)}</td>
                  <td className="p-2 font-mono">{fmt(r.franco_test_macro_f1)}</td>
                  <td className="p-2 font-mono">{fmt(r.both_test_lid_f1)}</td>
                  <td className="p-2 font-mono">{fmt(r.sent_test_acc)}</td>
                  <td className="p-2 font-mono font-bold text-sage-600">{fmt(r.sent_test_macro_f1)}</td>
                  <td className="p-2 font-mono">
                    {typeof r.trainable_params === "number" ? r.trainable_params.toLocaleString() : r.trainable_params}
                  </td>
                  <td className="p-2 font-mono">{r.training_time_sec === "NA" ? "—" : `${r.training_time_sec}s`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SpotlightCard>

      {/* Interactive Ablation + Subword + Dialect Charts */}
      <div className="grid gap-4 lg:grid-cols-3">
        <GroupedBarChart
          title="2×2 Ablation: WordCharCNN Jump"
          subtitle="Cfg 1 Raw → Cfg 2 Norm → Cfg 3 Raw+CNN → Cfg 4 Full → Cfg 5 Weighted"
          groups={ablGroups}
          valueFormat={(v) => v.toFixed(4)}
        />
        <GroupedBarChart
          title="Subword Fragmentation (AraBERTv02-Large vs mBERT)"
          subtitle="Lower = cleaner tokenization on Arabic dialects without breaking words"
          groups={subGroups}
          valueFormat={(v) => v.toFixed(2)}
        />
        <GroupedBarChart
          title="Dialect Accuracy: M2 vs M3 (+ Dialect Head)"
          subtitle="Dialect Aux Head lifts Gulf Acc (0.651 → 0.676) & F1 (0.640 → 0.663) with ~50% fewer params"
          groups={dialectGroups}
          valueFormat={(v) => v.toFixed(3)}
        />
      </div>

      {/* Detailed Ablation & Switch Tables */}
      <div className="grid gap-4 lg:grid-cols-2">
        <SpotlightCard hover={false}>
          <h3 className="mb-2 text-sm font-extrabold text-ink-900">Required 2×2 Ablations + 3-Seed Stability</h3>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-sand-200 text-ink-700">
                <tr>
                  <th className="p-2">Configuration</th>
                  <th className="p-2">Test F1</th>
                  <th className="p-2">OTHER_NE F1</th>
                  <th className="p-2">Franco F1</th>
                </tr>
              </thead>
              <tbody>
                {abl.map((r, i) => (
                  <tr key={i} className="border-t border-ink-900/5">
                    <td className="p-2 font-semibold">{String(r.experiment).replace("Â±", "±")}</td>
                    <td className="p-2 font-mono font-bold text-sage-600">{String(r.test_macro_f1).replace("Â±", "±")}</td>
                    <td className="p-2 font-mono">{r.test_other_ne_f1}</td>
                    <td className="p-2 font-mono">{String(r.franco_macro_f1).replace("Â±", "±")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>

        <SpotlightCard hover={false}>
          <h3 className="mb-2 text-sm font-extrabold text-ink-900">Switch-Point & Script Error Breakdown</h3>
          <div className="scroll-thin max-h-64 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-sand-200 text-ink-700">
                <tr>
                  <th className="p-2">Model</th>
                  <th className="p-2">Slice</th>
                  <th className="p-2">Tokens</th>
                  <th className="p-2">Macro-F1</th>
                </tr>
              </thead>
              <tbody>
                {[...sw.map((r) => ({ ...r, slice: r.category })), ...sc.map((r) => ({ ...r, slice: r.script }))].map((r, i) => (
                  <tr key={i} className="border-t border-ink-900/5">
                    <td className="p-2 font-semibold">{short(r.model ?? "")}</td>
                    <td className="p-2">{r.slice}</td>
                    <td className="p-2 font-mono">{r.tokens}</td>
                    <td className="p-2 font-mono font-bold text-sage-600">{r.macro_f1}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>
      </div>

      {/* Qualitative Explorer */}
      <SpotlightCard hover={false}>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-extrabold text-ink-900">Qualitative Held-Out Explorer (Gold vs Models 1–3)</h3>
          <div className="flex gap-2">
            {(["all", "both_test", "lid_franco_test"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFilter(f)}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                  filter === f ? "bg-ink-900 text-sand-50" : "bg-sand-200 text-ink-700 hover:bg-sand-300"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          {shown.map((s) => {
            const wrong = (arr: string[], i: number) => arr?.[i] && arr[i] !== s.gold_lid[i] && s.gold_lid[i] !== "IGNORE";
            return (
              <div key={s.id} className="rounded-xl border border-ink-900/10 bg-white/85 p-3 text-xs">
                <div className="mb-1 flex flex-wrap justify-between gap-2 font-mono text-[10px] text-ink-500">
                  <span>{s.id} · {s.split}</span>
                  {s.gold_sentiment && (
                    <span>
                      gold <b>{s.gold_sentiment}</b> · M2 <b>{s.hf_sentiment ?? "—"}</b> · M3 <b>{s.mt_sentiment ?? "—"}</b>
                    </span>
                  )}
                </div>
                <p className="mb-2 text-sm font-semibold" dir="auto">{s.raw_text}</p>
                <div className="flex flex-wrap gap-1.5" dir="auto">
                  {s.tokens.map((t: string, i: number) => (
                    <div key={i} className="rounded-lg border border-ink-900/10 bg-sand-50 px-2 py-1">
                      <div className="font-bold">{t}</div>
                      <div className="mt-0.5 flex flex-wrap gap-1 text-[9px] font-bold">
                        <span className={`rounded border px-1 ${tagStyle(s.gold_lid[i])}`}>G:{s.gold_lid[i]}</span>
                        {[["M1", s.scratch_lid], ["M2", s.hf_lid], ["M3", s.mt_lid]].map(([n, arr]: any) => (
                          <span
                            key={n}
                            className={`rounded border px-1 ${
                              wrong(arr, i) ? "border-clay-600 bg-clay-600 text-white" : "border-ink-900/10 text-ink-500"
                            }`}
                          >
                            {n}:{arr?.[i] ?? "—"}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </SpotlightCard>
    </div>
  );
}
