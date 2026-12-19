"use client";

import React from "react";
import { motion } from "framer-motion";
import { Counter, SectionTitle } from "./ui";
import { SpotlightCard } from "./ui21st";
import { GroupedBarChart, ProportionStrip } from "./InteractiveCharts";

export function EdaSection({ data }: { data: any }) {
  const eda = data?.eda ?? {};
  const dist = data?.eda_distributions ?? {};
  const unk = data?.unk_report ?? {};
  const lid = eda.lid_train;
  const sent = eda.sent_train;
  const own = eda.self_annotated;

  const cards = [
    { label: "LID train sentences", value: lid?.samples ?? 18353 },
    { label: "Sentiment train tweets", value: sent?.samples ?? 11229 },
    { label: "Self-annotated dual-task", value: own?.samples ?? 254 },
    { label: "Switch points in LID train", value: lid?.total_switch_points ?? 22142 },
  ];

  const lengthGroups = (dist.length_hist ?? []).map((r: any) => ({
    category: `${r.bucket} tok`,
    values: [
      { label: "LID Train (CS + Arabizi)", value: r.lid_train, color: "#0B6E7D" },
      { label: "Sentiment (ArSarcasm-v2)", value: r.sent_train, color: "#DF5333" },
    ],
  }));

  const switchGroups = (dist.switch_hist ?? []).map((r: any) => ({
    category: `${r.switches} sw`,
    values: [{ label: "Sentences", value: r.count, color: "#131416" }],
  }));

  const sentBalanceGroups = (dist.sent_balance ?? []).map((r: any) => ({
    category: r.label,
    values: [
      { label: "Train (11.2K)", value: r.sent_train, color: "#0B6E7D" },
      { label: "Official Test (3K)", value: r.sent_test, color: "#DF5333" },
      { label: "Self-Ann (254)", value: r.self_annotated, color: "#131416" },
    ],
  }));

  const unkGroups = [
    ["LID Val", unk.lid_val_raw_unk_rate, unk.lid_val_norm_unk_rate],
    ["LID Test", unk.lid_test_raw_unk_rate, unk.lid_test_norm_unk_rate],
    ["Franco Test", unk.franco_test_raw_unk_rate, unk.franco_test_norm_unk_rate],
    ["Sent Val", unk.sent_val_raw_unk_rate, unk.sent_val_norm_unk_rate],
  ]
    .filter((r) => typeof r[1] === "number")
    .map(([label, raw, norm]) => ({
      category: String(label),
      values: [
        { label: "Raw Text %", value: Number(((raw as number) * 100).toFixed(1)), color: "#DF5333" },
        { label: "Normalized %", value: Number(((norm as number) * 100).toFixed(1)), color: "#0B6E7D" },
      ],
    }));

  const lidTok = lid?.token_lid_distribution ?? {};
  const lidLang = lid?.language_groups ?? {};

  const cleaning = [
    ["MagedSaeed code-switching", "12,480", "12,441", "39 duplicates/empty"],
    ["Real Arabizi (non-synthetic)", "9,440", "9,422", "18 duplicates"],
    ["ArSarcasm-v2", "15,548", "15,471", "77 cross-split duplicates"],
    ["Self-annotated workbook", "250", "204 + 50 curated", "46 corrupted rows replaced"],
  ];

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="Data & EDA"
        title="100% Real Corpora Exploration & Normalization Audit"
        subtitle="Zero GPT or synthetic text. All distributions below are computed directly from the cleaned JSONL splits (fixed seed 42, verified zero cross-split leakage)."
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {cards.map((c, i) => (
          <motion.div
            key={c.label}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.05 }}
          >
            <SpotlightCard spotlightColor={i % 2 === 0 ? "rgba(11, 110, 125, 0.14)" : "rgba(223, 83, 51, 0.14)"}>
              <Counter value={c.value} className={`text-3xl font-extrabold ${i % 2 === 0 ? "text-sage-600" : "text-clay-600"}`} />
              <div className="mt-1 text-xs font-semibold text-ink-500">{c.label}</div>
            </SpotlightCard>
          </motion.div>
        ))}
      </div>

      {/* Interactive SVG Proportion Bars */}
      <SpotlightCard hover={false} className="space-y-5">
        <ProportionStrip
          title="LID Train Token Balance (204,672 tokens)"
          items={[
            { label: "AR", count: lidTok.AR ?? 0, color: "#0B6E7D" },
            { label: "EN", count: lidTok.EN ?? 0, color: "#131416" },
            { label: "OTHER_NE", count: lidTok.OTHER_NE ?? 0, color: "#DF5333" },
          ]}
        />
        <ProportionStrip
          title="LID Train Script & Code-Switching Composition (18,353 sentences)"
          items={[
            { label: "Franco (Arabizi)", count: lidLang["Franco"] ?? 0, color: "#DF5333" },
            { label: "Mixed AR+EN", count: lidLang["Mixed"] ?? 0, color: "#0B6E7D" },
            { label: "Arabic Only", count: lidLang["Arabic Only"] ?? 0, color: "#131416" },
            { label: "English Only", count: lidLang["English Only"] ?? 0, color: "#DDD9CE" },
          ]}
        />
      </SpotlightCard>

      {/* Interactive Vector Charts Grid */}
      <div className="grid gap-4 lg:grid-cols-2">
        <GroupedBarChart
          title="Sequence Length Distribution (Tokens / Sample)"
          subtitle="Spoken CS + Arabizi averages 11.15 tokens; tweets average 19.48"
          groups={lengthGroups}
        />
        <GroupedBarChart
          title="Within-Sentence Code-Switch Density (AR ↔ EN)"
          subtitle="Total 22,142 switch points (1.206 switches/sentence in LID train)"
          groups={switchGroups}
        />
        <GroupedBarChart
          title="Sentiment Distribution Shift (Train vs Official Test)"
          subtitle="Train is 45.8% Neutral while ArSarcasm-v2 Test shifts to 55.9% Negative"
          groups={sentBalanceGroups}
        />
        <GroupedBarChart
          title="M1 Multi-Script Normalization UNK-Rate Reduction (%)"
          subtitle={`Vocabulary (${unk.word_vocab_size?.toLocaleString?.() ?? "25,953"} words) built strictly from training splits`}
          groups={unkGroups}
          valueFormat={(v) => `${v}%`}
        />
      </div>

      {/* Cleaning + Biases */}
      <div className="grid gap-4 lg:grid-cols-2">
        <SpotlightCard hover={false}>
          <h3 className="mb-3 text-sm font-extrabold text-ink-900">Deduplication & Corruption Filtering Audit</h3>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-sand-200 text-ink-700">
                <tr>
                  <th className="p-2">Corpus</th>
                  <th className="p-2">Raw</th>
                  <th className="p-2">Cleaned</th>
                  <th className="p-2">Filtered</th>
                </tr>
              </thead>
              <tbody>
                {cleaning.map((r) => (
                  <tr key={r[0]} className="border-t border-ink-900/5">
                    {r.map((c, i) => (
                      <td key={i} className={`p-2 ${i === 0 ? "font-semibold" : ""}`}>{c}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>

        <SpotlightCard hover={false}>
          <h3 className="mb-2 text-sm font-extrabold text-ink-900">Dataset Provenance & Known Limitations (Defense Notes)</h3>
          <ul className="list-disc space-y-1.5 pl-5 text-xs leading-relaxed text-ink-700">
            <li>LID word tags are silver/rule-derived over real text; scores reflect context learning over mixed scripts.</li>
            <li>ArSarcasm-v2 official test shifts toward Negative + sarcasm, explaining why Val (`0.756`) exceeds Test (`0.664`).</li>
            <li>Dialect coverage skews toward MSA (`68%` of sentiment train); Maghrebi has only 38 training tweets.</li>
            <li>Real Arabizi corpus mixes Darija social text with curated Egyptian CS/Franco benchmark sentences.</li>
          </ul>
        </SpotlightCard>
      </div>
    </div>
  );
}
