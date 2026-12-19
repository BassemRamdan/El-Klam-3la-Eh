"use client";

import React from "react";
import { motion } from "framer-motion";
import { Building2, Cpu, Globe2, ShieldCheck, ShoppingBag, Smartphone } from "lucide-react";
import { Reveal, SectionTitle } from "./ui";
import { AnimatedBeamArchitecture, SpotlightCard, TiltCard3D } from "./ui21st";

const VERTICALS = [
  {
    icon: Smartphone,
    tag: "Telecom · CX Routing",
    title: "Telecom & ISP Ticket Triage",
    example: "الخدمة في ال server بطيئة awi ومفيش signal خالص",
    impact: "Automatically separates network outages ('signal', 'server') from praise, routing angry Egyptian/Franco tickets in real time.",
    span: "sm:col-span-7",
  },
  {
    icon: ShoppingBag,
    tag: "Retail · E-Commerce",
    title: "E-Commerce & Delivery Reviews",
    example: "ال delivery اتأخر ساعتين والأكل وصل بارد تماما",
    impact: "Tracks post-order sentiment across Egyptian, Gulf, Levantine and MSA reviews instead of dropping Franco slang as <UNK>.",
    span: "sm:col-span-5",
  },
  {
    icon: Building2,
    tag: "Fintech · Product Ops",
    title: "Fintech & Digital Banking CX",
    example: "بجد ال update الجديد سريع و UX شكله جميل",
    impact: "Measures app release reception across bilingual tech terms ('update', 'UX', 'crash') without losing Arabic negation cues.",
    span: "sm:col-span-5",
  },
  {
    icon: Globe2,
    tag: "Social · Brand Analytics",
    title: "Brand Listening & Social Analytics",
    example: "el movie كانت gamda gedan بصراحة!",
    impact: "Replaces two separate 24-layer encoders (406.2M trainable params) with one shared Multitask + Dialect Head model (204.3M trainable params — 49.7% savings via Model 3).",
    span: "sm:col-span-7",
  },
];

export function BusinessSection() {
  return (
    <section id="business" className="scroll-mt-24 space-y-6">
      <SectionTitle
        eyebrow="Product & architecture"
        title="EL Klam 3la eh as a MENA Customer Intelligence API"
        subtitle="Off-the-shelf English or MSA tools misread Egyptian Franco and code-switched social reviews. Our shared-encoder architecture handles both language detection and sentiment in one lightweight API pass."
      />

      {/* Business ROI Highlights with 3D tilt */}
      <div className="grid gap-4 md:grid-cols-3">
        {[
          {
            icon: Cpu,
            metric: "49.7% Fewer Params",
            sub: "204.3M trainable shared multitask encoder (+ Dialect Head) vs 406.2M separate encoders",
            accent: "bg-sage-500/15 text-sage-600",
            spot: "rgba(11, 110, 125, 0.14)",
          },
          {
            icon: ShieldCheck,
            metric: "Zero Data Leakage",
            sub: "100% real human corpora (MagedSaeed + Arabizi + ArSarcasm-v2)",
            accent: "bg-clay-100 text-clay-600",
            spot: "rgba(223, 83, 51, 0.16)",
          },
          {
            icon: Globe2,
            metric: "5 Arabic Dialects",
            sub: "Handles Egypt, Gulf, Levant, Maghrebi, MSA + English + Franco",
            accent: "bg-ink-900/10 text-ink-900",
            spot: "rgba(19, 20, 22, 0.1)",
          },
        ].map((item, idx) => {
          const Icon = item.icon;
          return (
            <Reveal key={item.metric} delay={idx * 0.06}>
              <TiltCard3D maxTilt={4}>
                <SpotlightCard spotlightColor={item.spot} className="flex items-start gap-3.5">
                  <motion.div
                    animate={{ rotate: [0, 4, -4, 0] }}
                    transition={{ duration: 6 + idx, repeat: Infinity, ease: "easeInOut" }}
                    className={`rounded-xl p-2.5 ${item.accent}`}
                  >
                    <Icon className="h-5 w-5" />
                  </motion.div>
                  <div>
                    <div className="text-lg font-extrabold text-ink-900">{item.metric}</div>
                    <p className="mt-0.5 text-xs leading-relaxed text-ink-500">{item.sub}</p>
                  </div>
                </SpotlightCard>
              </TiltCard3D>
            </Reveal>
          );
        })}
      </div>

      {/* Live Token-Packet Animated Beam Architecture */}
      <Reveal>
        <AnimatedBeamArchitecture />
      </Reveal>

      {/* Asymmetric Editorial Bento Grid for Industry Verticals */}
      <div className="grid gap-4 sm:grid-cols-12">
        {VERTICALS.map((v, i) => {
          const Icon = v.icon;
          return (
            <Reveal key={v.title} delay={i * 0.06} className={v.span}>
              <TiltCard3D maxTilt={3.5} className="h-full">
                <SpotlightCard
                  spotlightColor={i % 2 === 0 ? "rgba(223, 83, 51, 0.14)" : "rgba(11, 110, 125, 0.14)"}
                  className="flex h-full flex-col justify-between"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <div className={`rounded-xl p-2 ${i % 2 === 0 ? "bg-clay-100 text-clay-600" : "bg-sage-500/15 text-sage-600"}`}>
                          <Icon className="h-4 w-4" />
                        </div>
                        <h3 className="text-base font-extrabold text-ink-900">{v.title}</h3>
                      </div>
                      <span className="rounded-full border border-ink-900/10 bg-white/85 px-2.5 py-0.5 text-[10px] font-bold text-ink-500">
                        {v.tag}
                      </span>
                    </div>

                    <div className="mt-3 flex items-center justify-between gap-3 rounded-xl border border-ink-900/10 bg-white/90 px-3.5 py-2 shadow-2xs">
                      <span className="text-xs font-semibold text-ink-800" dir="auto">
                        &ldquo;{v.example}&rdquo;
                      </span>
                      {/* Animated miniature signal wave equalizer */}
                      <span className="flex shrink-0 items-end gap-0.5" aria-hidden="true">
                        {[0.5, 1, 0.65, 0.85].map((h, bi) => (
                          <motion.span
                            key={bi}
                            className={`w-1 rounded-full ${i % 2 === 0 ? "bg-clay-500" : "bg-sage-500"}`}
                            animate={{ height: [6, 14 * h + 4, 6] }}
                            transition={{ duration: 1.2 + bi * 0.25, repeat: Infinity, ease: "easeInOut", delay: bi * 0.15 }}
                          />
                        ))}
                      </span>
                    </div>
                  </div>
                  <p className="mt-2.5 text-xs leading-relaxed text-ink-700">{v.impact}</p>
                </SpotlightCard>
              </TiltCard3D>
            </Reveal>
          );
        })}
      </div>
    </section>
  );
}
