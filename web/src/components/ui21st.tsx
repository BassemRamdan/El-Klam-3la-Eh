"use client";

import React, { ReactNode, useEffect, useState } from "react";
import { AnimatePresence, motion, useMotionValue, useScroll, useSpring, useTransform } from "framer-motion";

/**
 * Spring-physics 3D Perspective Tilt wrapper with tactile specular light sweep.
 */
export function TiltCard3D({
  children,
  className = "",
  maxTilt = 5,
}: {
  children: ReactNode;
  className?: string;
  maxTilt?: number;
}) {
  const mx = useMotionValue(0.5);
  const my = useMotionValue(0.5);
  const sx = useSpring(mx, { stiffness: 220, damping: 24 });
  const sy = useSpring(my, { stiffness: 220, damping: 24 });
  const rotateY = useTransform(sx, [0, 1], [-maxTilt, maxTilt]);
  const rotateX = useTransform(sy, [0, 1], [maxTilt, -maxTilt]);

  return (
    <motion.div
      style={{ perspective: 1100, rotateX, rotateY, transformStyle: "preserve-3d" }}
      onMouseMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        mx.set((e.clientX - rect.left) / Math.max(1, rect.width));
        my.set((e.clientY - rect.top) / Math.max(1, rect.height));
      }}
      onMouseLeave={() => {
        mx.set(0.5);
        my.set(0.5);
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

/**
 * Infinite kinetic ticker ribbon showcasing real Arabizi/code-switch rewrites.
 */
export function KineticMarquee({
  items,
  reverse = false,
  duration = 28,
}: {
  items: Array<{ from: string; to: string; tag: "AR" | "EN" }>;
  reverse?: boolean;
  duration?: number;
}) {
  const doubled = [...items, ...items];
  return (
    <div className="relative overflow-hidden py-1.5 [mask-image:linear-gradient(to_right,transparent,black_8%,black_92%,transparent)]">
      <motion.div
        className="flex w-max gap-3"
        animate={{ x: reverse ? ["-50%", "0%"] : ["0%", "-50%"] }}
        transition={{ duration, repeat: Infinity, ease: "linear" }}
      >
        {doubled.map((it, idx) => (
          <div
            key={`${it.from}-${idx}`}
            className="inline-flex items-center gap-2 rounded-full border border-ink-900/10 bg-white/80 px-3.5 py-1.5 text-xs font-bold shadow-2xs backdrop-blur-sm"
          >
            <span className="font-mono text-clay-600">{it.from}</span>
            <span className="text-ink-400">→</span>
            <span className="text-ink-900" dir="auto">{it.to}</span>
            <span
              className={`rounded-md px-1.5 py-0.5 text-[9px] font-extrabold ${
                it.tag === "AR" ? "bg-sage-500/15 text-sage-600" : "bg-ink-900/10 text-ink-900"
              }`}
            >
              {it.tag}
            </span>
          </div>
        ))}
      </motion.div>
    </div>
  );
}

/**
 * 21st.dev / Magic UI inspired cursor-tracking Spotlight Bento Card
 * wrapped cleanly in the calm 4-color EL Klam 3la eh palette.
 */
export function SpotlightCard({
  children,
  className = "",
  borderBeam = false,
  hover = true,
  spotlightColor = "rgba(11, 110, 125, 0.11)",
}: {
  children: ReactNode;
  className?: string;
  borderBeam?: boolean;
  hover?: boolean;
  spotlightColor?: string;
}) {
  const [pos, setPos] = useState({ x: -200, y: -200, active: false });

  return (
    <div
      onMouseMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        setPos({ x: e.clientX - rect.left, y: e.clientY - rect.top, active: true });
      }}
      onMouseLeave={() => setPos((p) => ({ ...p, active: false }))}
      className={`group relative overflow-hidden rounded-2xl border border-ink-900/10 bg-[#FFFFFF]/80 p-5 shadow-[0_8px_30px_-14px_rgba(34,48,66,0.14)] backdrop-blur-md transition duration-300 ${
        hover ? "hover:-translate-y-0.5 hover:border-sage-500/35 hover:shadow-[0_18px_40px_-18px_rgba(34,48,66,0.22)]" : ""
      } ${className}`}
    >
      {/* Animated conic-gradient border beam around flagship cards */}
      {borderBeam && (
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 rounded-2xl p-[1.5px] opacity-85"
          style={{
            WebkitMask: "linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0)",
            WebkitMaskComposite: "xor",
            maskComposite: "exclude",
          }}
        >
          <div
            className="animate-border-spin absolute -inset-[120%] bg-[conic-gradient(from_0deg,transparent_0_240deg,#0B6E7D_290deg,#DF5333_330deg,transparent_360deg)]"
          />
        </div>
      )}

      {/* Cursor-tracking radial spotlight */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 transition-opacity duration-300"
        style={{
          opacity: pos.active ? 1 : 0,
          background: `radial-gradient(360px circle at ${pos.x}px ${pos.y}px, ${spotlightColor}, transparent 72%)`,
        }}
      />

      <div className="relative z-10">{children}</div>
    </div>
  );
}

/**
 * 21st.dev / Aceternity-style cycling FlipWords for code-switched expressions.
 */
export function FlipWords({
  words,
  intervalMs = 2600,
  className = "",
}: {
  words: string[];
  intervalMs?: number;
  className?: string;
}) {
  const [idx, setIdx] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setIdx((i) => (i + 1) % words.length), intervalMs);
    return () => clearInterval(id);
  }, [words.length, intervalMs]);

  return (
    <span className={`relative inline-grid align-baseline overflow-hidden ${className}`}>
      <AnimatePresence initial={false} mode="wait">
        <motion.span
          key={words[idx]}
          initial={{ opacity: 0, y: 18, filter: "blur(6px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          exit={{ opacity: 0, y: -18, filter: "blur(6px)" }}
          transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}
          className="col-start-1 row-start-1 inline-block"
          dir="auto"
        >
          {words[idx]}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}

/**
 * Smooth spring-physics scroll progress hairline under the navbar.
 */
export function ScrollProgressBeam() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 260, damping: 32, restDelta: 0.001 });
  return (
    <motion.div
      aria-hidden
      style={{ scaleX }}
      className="h-[2.5px] w-full origin-left bg-gradient-to-r from-sage-500 via-clay-500 to-ink-900"
    />
  );
}

/**
 * 21st.dev / Magic UI Animated Beam Pipeline Architecture Diagram:
 * Raw Mixed Comment -> M1 Normalizer -> 3 Model Comparison Arena -> Production JSON API.
 */
export function AnimatedBeamArchitecture() {
  const [selectedNode, setSelectedNode] = useState<"m1" | "m2" | "m3" | "norm">("m3");

  const NODE_DETAILS = {
    norm: {
      badge: "Step 2 · M1 Multi-Script Normalizer",
      title: "Rule-Based + 9.6K Arabizi Lexicon",
      metric: "UNK rate cut cleanly (29.9% → 25.0% on real tweets; 89% → 85.6% Franco OOV reduction)",
      desc: "Preserves negation & emojis while mapping Arabizi (3ayez → عايز, 7aga → حاجة) and Arabized English (كومنت → comment) deterministically.",
    },
    m1: {
      badge: "Model 1 · Built From Scratch",
      title: "Custom PyTorch Word + CharCNN Transformer",
      metric: "3.59M params · LID F1 0.9966 · Franco F1 0.8920",
      desc: "Hand-coded sinusoidal PE, scaled dot-product + multi-head attention (zero nn.Transformer). Proves CharCNN + M1 normalization drives real OOV accuracy.",
    },
    m2: {
      badge: "Model 2 · Separate AraBERTv02-Large-Twitter Pair",
      title: "Two Independent AraBERTv02-Large-Twitter Encoders",
      metric: "406.2M trainable · LID F1 0.9984 · Sent 70.8% Acc (0.6693 F1)",
      desc: "24-layer Arabic-Twitter models (CLS+Mean pooling, smoothed weights p=0.15, label smoothing 0.05) — raising Sentiment Test Macro-F1 by +13.4 pts above TF-IDF (0.5351) and hitting 76.9% Val Acc.",
    },
    m3: {
      badge: "Model 3 · Flagship Multitask + Dialect Head",
      title: "Shared AraBERTv02-Large-Twitter + LID, Sentiment & Dialect Heads",
      metric: "204.3M trainable (49.7% saved) · LID F1 0.9978 · Sent 70.2% Acc",
      desc: "Auxiliary Dialect Head + task-pure batches cut trainable parameters by 49.7% while matching M2 on Sentiment (0.6681 vs 0.6693 F1), Franco Acc (0.9984), and boosting Gulf Accuracy (0.6760 vs 0.6511).",
    },
  }[selectedNode];

  return (
    <SpotlightCard borderBeam hover={false} className="!p-5 sm:!p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sage-500/12 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-sage-600">
            <span className="h-1.5 w-1.5 rounded-full bg-sage-500 animate-ping" />
            Animated Beam Architecture
          </span>
          <h3 className="mt-1.5 text-base font-extrabold text-ink-900 sm:text-lg">
            End-to-End Inference Graph (Click any node to inspect telemetry)
          </h3>
        </div>
        <span className="rounded-lg border border-ink-900/10 bg-white/85 px-2.5 py-1 font-mono text-[11px] font-semibold text-ink-700">
          POST /api/analyze → JSON
        </span>
      </div>

      {/* Desktop interactive beam diagram */}
      <div className="relative hidden rounded-2xl border border-ink-900/10 bg-sand-100/70 p-6 lg:block">
        {/* Continuous SVG connecting paths + animated glowing pulses */}
        <svg viewBox="0 0 920 260" className="pointer-events-none absolute inset-0 h-full w-full" preserveAspectRatio="none">
          <defs>
            <linearGradient id="beam-teal" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#0B6E7D" stopOpacity="0" />
              <stop offset="50%" stopColor="#0B6E7D" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#7DD3DC" stopOpacity="0" />
            </linearGradient>
            <linearGradient id="beam-clay" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#DF5333" stopOpacity="0" />
              <stop offset="50%" stopColor="#DF5333" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#FAD9CF" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Static structural rails + animated beam pulses + moving glowing packet orbs */}
          {[
            "M 185 130 L 290 130",
            "M 450 130 C 510 130, 505 46, 565 46",
            "M 450 130 L 565 130",
            "M 450 130 C 510 130, 505 214, 565 214",
            "M 735 46 C 785 46, 790 130, 820 130",
            "M 735 130 L 820 130",
            "M 735 214 C 785 214, 790 130, 820 130",
          ].map((d, idx) => {
            const isSage = idx === 2 || idx === 3 || idx === 6;
            const orbColor = isSage ? "#0B6E7D" : "#DF5333";
            const durSec = `${(2.0 + (idx % 3) * 0.45).toFixed(2)}s`;
            return (
              <g key={d}>
                <path d={d} fill="none" stroke="#131416" strokeOpacity="0.15" strokeWidth="2" />
                <motion.path
                  d={d}
                  fill="none"
                  stroke={isSage ? "url(#beam-teal)" : "url(#beam-clay)"}
                  strokeWidth="3.2"
                  strokeLinecap="round"
                  strokeDasharray="34 140"
                  animate={{ strokeDashoffset: [174, -174] }}
                  transition={{
                    duration: 2.0 + (idx % 3) * 0.45,
                    repeat: Infinity,
                    ease: "linear",
                    delay: idx * 0.2,
                  }}
                />
                <circle r="4.5" fill={orbColor} opacity="0.92">
                  <animateMotion dur={durSec} repeatCount="indefinite" path={d} begin={`${(idx * 0.25).toFixed(2)}s`} />
                </circle>
                <circle r="8.5" fill={orbColor} opacity="0.22">
                  <animateMotion dur={durSec} repeatCount="indefinite" path={d} begin={`${(idx * 0.25).toFixed(2)}s`} />
                </circle>
              </g>
            );
          })}
        </svg>

        <div className="relative z-10 grid grid-cols-[180px_165px_185px_160px] items-center justify-between gap-4">
          {/* Col 1: Raw Input */}
          <div className="rounded-xl border border-ink-900/15 bg-white/95 p-3 shadow-sm">
            <div className="text-[10px] font-bold uppercase tracking-wider text-ink-500">1 · Raw Social Post</div>
            <div className="mt-1 text-xs font-bold text-ink-900" dir="auto">el service بطيئة awi</div>
            <div className="mt-1 font-mono text-[10px] text-clay-600">AR + EN + Arabizi</div>
          </div>

          {/* Col 2: M1 Normalizer */}
          <button
            type="button"
            onClick={() => setSelectedNode("norm")}
            className={`rounded-xl border p-3 text-left shadow-sm transition ${
              selectedNode === "norm"
                ? "border-clay-500 bg-clay-100/90 ring-2 ring-clay-400/40"
                : "border-ink-900/15 bg-white/95 hover:border-clay-400"
            }`}
          >
            <div className="text-[10px] font-bold uppercase tracking-wider text-clay-600">2 · M1 Normalizer</div>
            <div className="mt-1 text-xs font-extrabold text-ink-900">9.6K Franco Lexicon</div>
            <div className="mt-1 text-[10px] text-ink-500">Clean · 3ayez→عايز</div>
          </button>

          {/* Col 3: 3 Parallel Models */}
          <div className="flex flex-col gap-3">
            {[
              { id: "m1" as const, tag: "M1 · 3.59M", name: "Scratch Transformer", accent: "ink" },
              { id: "m2" as const, tag: "M2 · 406.2M", name: "Separate AraBERT-Lg", accent: "clay" },
              { id: "m3" as const, tag: "M3 · 204.3M ★", name: "Multitask + Dialect", accent: "sage" },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setSelectedNode(m.id)}
                className={`rounded-xl border px-3 py-2 text-left shadow-sm transition ${
                  selectedNode === m.id
                    ? "border-sage-500 bg-sage-500 text-white ring-2 ring-sage-300/60"
                    : "border-ink-900/15 bg-white/95 text-ink-900 hover:border-sage-400"
                }`}
              >
                <div className={`text-[10px] font-mono font-bold ${selectedNode === m.id ? "text-sand-100" : "text-sage-600"}`}>
                  {m.tag}
                </div>
                <div className="text-xs font-extrabold">{m.name}</div>
              </button>
            ))}
          </div>

          {/* Col 4: Output Payload */}
          <div className="rounded-xl border border-sage-500/35 bg-ink-900 p-3 text-sand-50 shadow-md">
            <div className="text-[10px] font-bold uppercase tracking-wider text-sage-300">4 · CX Payload</div>
            <div className="mt-1 text-xs font-bold">Word LID + Sentiment</div>
            <div className="mt-1 font-mono text-[10px] text-clay-200">Switch pts + Neg SLA</div>
          </div>
        </div>
      </div>

      {/* Mobile compact pipeline selector */}
      <div className="grid gap-2 sm:grid-cols-2 lg:hidden">
        {(["norm", "m1", "m2", "m3"] as const).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setSelectedNode(k)}
            className={`rounded-xl border p-3 text-left text-xs font-bold transition ${
              selectedNode === k
                ? "border-sage-500 bg-sage-500 text-white"
                : "border-ink-900/10 bg-white/90 text-ink-900"
            }`}
          >
            {k === "norm" && "2 · M1 Normalizer (9.6K Lexicon)"}
            {k === "m1" && "3A · Scratch Transformer (3.59M)"}
            {k === "m2" && "3B · Separate AraBERT-Lg (406.2M)"}
            {k === "m3" && "3C · Multitask + Dialect (204.3M ★)"}
          </button>
        ))}
      </div>

      {/* Live Selected Node Telemetry Drawer */}
      <AnimatePresence mode="wait">
        <motion.div
          key={selectedNode}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -6 }}
          transition={{ duration: 0.22 }}
          className="mt-4 flex flex-col gap-2 rounded-xl border border-ink-900/10 bg-white/85 p-4 sm:flex-row sm:items-center sm:justify-between"
        >
          <div>
            <div className="text-[10px] font-bold uppercase tracking-wider text-clay-600">{NODE_DETAILS.badge}</div>
            <div className="mt-0.5 text-sm font-extrabold text-ink-900">{NODE_DETAILS.title}</div>
            <p className="mt-1 max-w-3xl text-xs leading-relaxed text-ink-700">{NODE_DETAILS.desc}</p>
          </div>
          <div className="shrink-0 rounded-xl border border-sage-500/25 bg-sage-500/10 px-3 py-2 font-mono text-[11px] font-bold text-sage-600">
            {NODE_DETAILS.metric}
          </div>
        </motion.div>
      </AnimatePresence>
    </SpotlightCard>
  );
}

/**
 * 21st.dev Floating Quick-Jump Navigation Dock fixed centered at the bottom.
 */
export function FloatingDock({
  activeSection,
  onSelectLabTab,
}: {
  activeSection: string;
  onSelectLabTab: (tab: "eda" | "models" | "eval") => void;
}) {
  const items = [
    { label: "Top", href: "#top", id: "top" },
    { label: "Pipeline", href: "#business", id: "business" },
    { label: "Live AI", href: "#demo", id: "demo" },
    { label: "EDA", href: "#workbench", id: "eda", tab: "eda" as const },
    { label: "Models", href: "#workbench", id: "models", tab: "models" as const },
    { label: "Benchmarks", href: "#workbench", id: "eval", tab: "eval" as const },
    { label: "Docs RAG", href: "#docs", id: "docs" },
  ];

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-40 hidden justify-center md:flex">
      <nav
        aria-label="Quick dock navigation"
        className="pointer-events-auto flex items-center gap-1 rounded-2xl border border-ink-900/15 bg-[#FFFFFF]/90 px-2 py-1.5 shadow-[0_14px_38px_-10px_rgba(34,48,66,0.28)] backdrop-blur-lg"
      >
        {items.map((it) => {
          const on = activeSection === it.id;
          return (
            <a
              key={it.id}
              href={it.href}
              onClick={() => {
                if (it.tab) onSelectLabTab(it.tab);
              }}
              className={`rounded-xl px-3 py-1.5 text-[11px] font-bold transition-all duration-200 hover:-translate-y-0.5 ${
                on
                  ? "bg-ink-900 text-sand-50 shadow-sm"
                  : "text-ink-700 hover:bg-sand-200/80 hover:text-ink-900"
              }`}
            >
              {it.label}
            </a>
          );
        })}
      </nav>
    </div>
  );
}
