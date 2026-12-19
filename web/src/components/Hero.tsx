"use client";

import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowDownRight, ArrowRight } from "lucide-react";
import { FlipWords, KineticMarquee } from "./ui21st";

const SPECIMENS = [
  {
    id: "review",
    code: "SCENE 01 / SOCIAL",
    sentiment: "Positive",
    summary: "Egypt · Social Cinema Review",
    tokens: [
      { w: "el", norm: "el", tag: "EN" as const, note: "Arabizi-spelled article tagged EN in context" },
      { w: "movie", norm: "movie", tag: "EN" as const, note: "English noun switch trigger" },
      { w: "كانت", norm: "كانت", tag: "AR" as const, note: "Arabic past verb" },
      { w: "gamda", norm: "جامدة", tag: "AR" as const, note: "Arabizi slang normalized by M1 lexicon" },
      { w: "gedan", norm: "جدا", tag: "AR" as const, note: "Intensifier mapped to MSA form" },
      { w: "بصراحة!", norm: "بصراحة!", tag: "AR" as const, note: "Arabic emphasis + sentiment cue" },
    ],
  },
  {
    id: "support",
    code: "SCENE 02 / TELECOM CX",
    sentiment: "Negative",
    summary: "ISP Customer Complaint",
    tokens: [
      { w: "الخدمة", norm: "الخدمة", tag: "AR" as const, note: "Domain topic token (Arabic)" },
      { w: "بطيئة", norm: "بطيئة", tag: "AR" as const, note: "Primary negative sentiment anchor" },
      { w: "awi", norm: "قوي", tag: "AR" as const, note: "Egyptian Franco amplifier" },
      { w: "ومفيش", norm: "ومفيش", tag: "AR" as const, note: "Dialect negation marker preserved" },
      { w: "signal", norm: "signal", tag: "EN" as const, note: "Embedded English telecom term" },
      { w: "خالص", norm: "خالص", tag: "AR" as const, note: "Negative closure intensifier" },
    ],
  },
  {
    id: "franco",
    code: "SCENE 03 / MIXED FRANCO",
    sentiment: "Neutral",
    summary: "4 Code-Switch Boundaries",
    tokens: [
      { w: "أنا", norm: "انا", tag: "AR" as const, note: "Alef normalized cleanly" },
      { w: "3ayez", norm: "عايز", tag: "AR" as const, note: "Numeral '3' → 'ع' via 9.6K Arabizi map" },
      { w: "أروح", norm: "اروح", tag: "AR" as const, note: "Colloquial verb" },
      { w: "ال", norm: "ال", tag: "AR" as const, note: "Definite article prefix before EN noun" },
      { w: "mall", norm: "mall", tag: "EN" as const, note: "Mid-phrase English switch" },
      { w: "مع", norm: "مع", tag: "AR" as const, note: "Switch back to Arabic" },
      { w: "my", norm: "my", tag: "EN" as const, note: "English possessive switch" },
      { w: "friends", norm: "friends", tag: "EN" as const, note: "English head noun" },
    ],
  },
];

const MARQUEE_ROW_A = [
  { from: "3ayez", to: "عايز", tag: "AR" as const },
  { from: "gamda", to: "جامدة", tag: "AR" as const },
  { from: "كومنت", to: "comment", tag: "EN" as const },
  { from: "7aga", to: "حاجة", tag: "AR" as const },
  { from: "signal", to: "signal", tag: "EN" as const },
  { from: "msh", to: "مش", tag: "AR" as const },
  { from: "7elw", to: "حلو", tag: "AR" as const },
];

const MARQUEE_ROW_B = [
  { from: "gedan", to: "جدا", tag: "AR" as const },
  { from: "update", to: "update", tag: "EN" as const },
  { from: "awi", to: "قوي", tag: "AR" as const },
  { from: "سيرفر", to: "server", tag: "EN" as const },
  { from: "5alas", to: "خلاص", tag: "AR" as const },
  { from: "delivery", to: "delivery", tag: "EN" as const },
  { from: "7abibi", to: "حبيبي", tag: "AR" as const },
];

export function Hero() {
  const [sceneIdx, setSceneIdx] = useState(0);
  const [focusTok, setFocusTok] = useState<number>(3);
  const scene = SPECIMENS[sceneIdx];
  const activeTok = scene.tokens[focusTok] ?? scene.tokens[0];

  return (
    <section className="relative pt-2 pb-4 sm:pt-5">
      {/* 1. Architectural Exhibition Ledger Top Bar (0% pill boilerplate) */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-y border-ink-900/15 py-2.5 font-mono text-[10px] font-bold uppercase tracking-[0.18em] text-ink-500 sm:text-[11px]">
        <span className="text-ink-900">01 / MENA CODE-SWITCHING INSTRUMENT</span>
        <span className="hidden md:inline">ARABIC · ENGLISH · FRANCO-ARABIZI</span>
        <span className="flex items-center gap-2 text-sage-600">
          <span className="h-1.5 w-1.5 rounded-full bg-sage-500 animate-pulse" />
          ALEXANDRIA NATIONAL UNIV · 0% SYNTHETIC DATA
        </span>
      </div>

      {/* 2. Asymmetric Swiss Editorial Grid (Full Poster Typography + Right Voice Ledger) */}
      <div className="grid gap-8 pt-7 pb-8 lg:grid-cols-[1.45fr_0.55fr] lg:gap-10 lg:pt-9">
        {/* Left: Giant Editorial Statement + Interactive Linguistic Stage */}
        <div className="space-y-6">
          <div>
            <h1 className="text-4xl font-extrabold leading-[1.03] tracking-[-0.035em] text-ink-900 sm:text-6xl lg:text-[4.25rem]">
              Real speech crosses{" "}
              <FlipWords
                words={["Arabic → Franco", "3ayez → عايز", "AR ↔ EN Switches", "5 Dialects + Slang"]}
                className="gradient-text animate-shimmer pb-1"
              />
            </h1>
            <p
              className="mt-2.5 text-lg font-extrabold text-clay-500 sm:text-[1.38rem]"
              dir="rtl"
              style={{ fontFamily: "var(--font-arabic), sans-serif" }}
            >
              الكلام ما بيتقالش بلغة واحدة — كل كلمة بتتقرأ وتتفهم صح.
            </p>
          </div>

          {/* Interactive Word Specimen Instrument directly in Hero (hover or click any word!) */}
          <div className="border-t border-ink-900/12 pt-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-[10px] font-bold uppercase tracking-[0.16em] text-ink-500">
                Interactive Specimen — Hover or click any word below
              </div>
              <div className="flex flex-wrap gap-1.5">
                {SPECIMENS.map((sp, i) => (
                  <button
                    key={sp.id}
                    type="button"
                    onClick={() => {
                      setSceneIdx(i);
                      setFocusTok(Math.min(1, sp.tokens.length - 1));
                    }}
                    className={`border-b-2 px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase transition ${
                      sceneIdx === i
                        ? "border-clay-500 text-ink-900"
                        : "border-transparent text-ink-500 hover:text-ink-900"
                    }`}
                  >
                    {sp.code}
                  </button>
                ))}
              </div>
            </div>

            {/* Large Typographic Interactive Word Tokens */}
            <AnimatePresence initial={false} mode="wait">
              <motion.div
                key={scene.id}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.25 }}
                className="flex flex-wrap items-end gap-x-3 gap-y-3"
                dir="auto"
              >
                {scene.tokens.map((tok, i) => {
                  const isActive = i === focusTok;
                  const changed = tok.w !== tok.norm;
                  return (
                    <motion.button
                      key={`${tok.w}-${i}`}
                      type="button"
                      onMouseEnter={() => setFocusTok(i)}
                      onClick={() => setFocusTok(i)}
                      whileHover={{ y: -3 }}
                      className={`group relative rounded-xl px-2.5 py-1.5 text-left transition ${
                        isActive
                          ? "bg-ink-900 text-white shadow-md"
                          : "bg-white/75 text-ink-900 hover:bg-white border border-ink-900/10"
                      }`}
                    >
                      <span className="block text-xl font-extrabold tracking-tight sm:text-2xl">{tok.w}</span>
                      <span className="mt-0.5 flex items-center gap-1.5 font-mono text-[9.5px] font-bold uppercase">
                        <span
                          className={
                            isActive
                              ? tok.tag === "AR"
                                ? "text-sage-300"
                                : "text-clay-400"
                              : tok.tag === "AR"
                                ? "text-sage-500"
                                : "text-clay-500"
                          }
                        >
                          {tok.tag}
                        </span>
                        {changed && (
                          <span className={isActive ? "text-sand-200" : "text-ink-500"}>→ {tok.norm}</span>
                        )}
                      </span>
                    </motion.button>
                  );
                })}
              </motion.div>
            </AnimatePresence>

            {/* Live Specimen Readout Line */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-l-2 border-sage-500 pl-3.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-bold text-sage-600">[{activeTok.tag}]</span>
                <span className="font-bold text-ink-900" dir="auto">
                  {activeTok.w} {activeTok.w !== activeTok.norm ? `→ ${activeTok.norm}` : ""}
                </span>
                <span className="text-ink-500">— {activeTok.note}</span>
              </div>
              <span
                className={`rounded-md px-2.5 py-0.5 font-mono text-[10px] font-extrabold uppercase ${
                  scene.sentiment === "Positive"
                    ? "bg-sage-500 text-white"
                    : scene.sentiment === "Negative"
                      ? "bg-clay-500 text-white"
                      : "bg-ink-900 text-white"
                }`}
              >
                M3 Sentiment: {scene.sentiment}
              </span>
            </div>
          </div>
        </div>

        {/* Right Side: Architectural Vertical Metrics & Action Column */}
        <div className="flex flex-col justify-between gap-6 border-t border-ink-900/12 pt-6 lg:border-l lg:border-t-0 lg:pl-8 lg:pt-0">
          <div className="space-y-4">
            <p className="text-sm leading-relaxed text-ink-700">
              <strong className="text-ink-900">EL Klam 3la eh</strong> compares three neural architectures on real MENA social text: a pure from-scratch Transformer, two separate AraBERTv02-Large-Twitter models, and a shared Multitask + Dialect Head model cutting trainable parameters in half.
            </p>

            {/* Clean Typographic Metric Ledger (No repetitive mini-cards!) */}
            <div className="divide-y divide-ink-900/10 border-y border-ink-900/12">
              {[
                { label: "LID Test Macro-F1", value: "0.9984", note: "M2 Large / M3: 0.9978 · Both Test: 1.000", accent: "text-sage-600" },
                { label: "Sentiment Test Accuracy", value: "70.8%", note: "0.6693 Macro-F1 (+13.4 pts vs TF-IDF) · Val 76.9%", accent: "text-clay-500" },
                { label: "Shared Encoder footprint", value: "49.7% saved", note: "204.3M vs 406.2M trainable params", accent: "text-ink-900" },
              ].map((row) => (
                <div key={row.label} className="flex items-baseline justify-between py-2.5">
                  <div>
                    <div className="text-xs font-bold text-ink-900">{row.label}</div>
                    <div className="text-[10px] text-ink-500">{row.note}</div>
                  </div>
                  <div className={`font-mono text-lg font-extrabold ${row.accent}`}>{row.value}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-2.5">
            <motion.a
              href="#demo"
              whileHover={{ x: 3 }}
              whileTap={{ scale: 0.98 }}
              className="flex items-center justify-between rounded-xl bg-ink-900 px-4 py-3 text-sm font-bold text-white shadow-md transition hover:bg-sage-500"
            >
              <span>Test custom sentence live</span>
              <ArrowDownRight className="h-4 w-4 text-sage-300" />
            </motion.a>
            <motion.a
              href="#workbench"
              whileHover={{ x: 3 }}
              className="flex items-center justify-between rounded-xl border border-ink-900/20 bg-white/80 px-4 py-2.5 text-sm font-bold text-ink-900 transition hover:border-clay-500 hover:text-clay-500"
            >
              <span>Inspect EDA, Heatmaps & Losses</span>
              <ArrowRight className="h-4 w-4" />
            </motion.a>
          </div>
        </div>
      </div>

      {/* 3. Continuous Opposing Specimen Marquee */}
      <div className="space-y-1.5 border-y border-ink-900/12 py-3">
        <KineticMarquee items={MARQUEE_ROW_A} duration={26} />
        <KineticMarquee items={MARQUEE_ROW_B} reverse duration={30} />
      </div>
    </section>
  );
}
