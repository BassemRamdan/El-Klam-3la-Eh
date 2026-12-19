"use client";

import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AnimatedCanvasBg } from "@/components/AnimatedCanvasBg";
import { EklamLogo } from "@/components/EklamLogo";
import { Hero } from "@/components/Hero";
import { BusinessSection } from "@/components/BusinessSection";
import { LiveAnalyzer } from "@/components/LiveAnalyzer";
import { EdaSection } from "@/components/EdaSection";
import { ModelsSection } from "@/components/ModelsSection";
import { EvaluationSection } from "@/components/EvaluationSection";
import { DocsChat } from "@/components/DocsChat";
import { Card } from "@/components/ui";
import { FloatingDock, ScrollProgressBeam, SpotlightCard } from "@/components/ui21st";

const NAV = [
  { id: "business", label: "Product & Flow" },
  { id: "demo", label: "Live Studio" },
  { id: "workbench", label: "EDA & Benchmarks" },
  { id: "docs", label: "Docs RAG" },
];

type LabTab = "eda" | "models" | "eval";

export default function HomePage() {
  const [dashboard, setDashboard] = useState<any>(null);
  const [active, setActive] = useState("top");
  const [labTab, setLabTab] = useState<LabTab>("eda");

  useEffect(() => {
    fetch("/data/m5_dashboard_data.json")
      .then((r) => (r.ok ? r.json() : null))
      .then(setDashboard)
      .catch(() => null);
  }, []);

  useEffect(() => {
    const ids = ["top", "business", "demo", "workbench", "docs"];
    const updateActive = () => {
      const probeY = window.scrollY + 200;
      let current = "top";
      for (const id of ids) {
        const el = document.getElementById(id);
        if (!el) continue;
        const top = el.getBoundingClientRect().top + window.scrollY;
        if (probeY >= top) current = id;
      }
      setActive(current);
    };
    updateActive();
    window.addEventListener("scroll", updateActive, { passive: true });
    return () => window.removeEventListener("scroll", updateActive);
  }, [dashboard]);

  return (
    <div className="relative min-h-screen pb-16">
      <AnimatedCanvasBg />

      <header className="sticky top-0 z-30 border-b border-ink-900/10 bg-[#F7F6F2]/88 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <a href="#top" aria-label="EL Klam 3la eh home">
            <EklamLogo size="sm" />
          </a>
          <nav className="flex flex-wrap gap-1.5">
            {NAV.map((n) => (
              <a
                key={n.id}
                href={`#${n.id}`}
                onClick={() => {
                  if (n.id === "workbench") setLabTab("eda");
                }}
                className={`relative rounded-xl px-3.5 py-1.5 text-xs font-semibold transition ${
                  active === n.id ? "text-sand-50" : "text-ink-700 hover:bg-sand-200"
                }`}
              >
                {active === n.id && (
                  <motion.span
                    layoutId="nav-pill"
                    className="absolute inset-0 rounded-xl bg-ink-900"
                    transition={{ type: "spring", stiffness: 380, damping: 30 }}
                  />
                )}
                <span className="relative">{n.label}</span>
              </a>
            ))}
          </nav>
        </div>
        <ScrollProgressBeam />
      </header>

      <main id="top" className="relative z-10 mx-auto max-w-7xl space-y-16 px-4 py-8 sm:px-6">
        <Hero />
        <BusinessSection />
        <LiveAnalyzer />

        {/* Interactive Research & Evaluation Workbench */}
        <section id="workbench" className="scroll-mt-24 space-y-6">
          <SpotlightCard hover={false} className="flex flex-col gap-4 !p-5 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="text-[11px] font-bold uppercase tracking-[0.2em] text-clay-600">
                Research & Defense Workbench
              </div>
              <h2 className="text-xl font-extrabold text-ink-900 sm:text-2xl">
                Switch views without scrolling through giant walls of charts
              </h2>
            </div>

            <div className="flex flex-wrap gap-1.5 rounded-xl bg-sand-200/80 p-1">
              {[
                { id: "eda", label: "1 · Data & EDA" },
                { id: "models", label: "2 · Models & Loss Curves" },
                { id: "eval", label: "3 · Evaluation & Matrices" },
              ].map((tab) => {
                const isOn = labTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setLabTab(tab.id as LabTab)}
                    className={`relative rounded-lg px-3.5 py-2 text-xs font-bold transition ${
                      isOn ? "text-white" : "text-ink-700 hover:text-ink-900"
                    }`}
                  >
                    {isOn && (
                      <motion.span
                        layoutId="lab-tab-pill"
                        className="absolute inset-0 rounded-lg bg-sage-500 shadow-sm"
                        transition={{ type: "spring", stiffness: 360, damping: 28 }}
                      />
                    )}
                    <span className="relative">{tab.label}</span>
                  </button>
                );
              })}
            </div>
          </SpotlightCard>

          {!dashboard ? (
            <Card hover={false}>
              <div className="text-sm text-ink-500">Loading M1–M5 metrics…</div>
            </Card>
          ) : (
            <AnimatePresence mode="wait">
              <motion.div
                key={labTab}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.25 }}
              >
                {labTab === "eda" && <EdaSection data={dashboard} />}
                {labTab === "models" && <ModelsSection data={dashboard} />}
                {labTab === "eval" && <EvaluationSection data={dashboard} />}
              </motion.div>
            </AnimatePresence>
          )}
        </section>

        <DocsChat />
      </main>

      <FloatingDock
        activeSection={active === "workbench" ? labTab : active}
        onSelectLabTab={(tab) => setLabTab(tab)}
      />

      <footer className="relative z-10 mt-12 border-t border-ink-900/10 bg-[#F7F6F2]/92 py-8 pb-20">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 text-xs text-ink-500 sm:px-6">
          <EklamLogo size="sm" />
          <p>
            NLP Final Project · Option 1 (Cross-Lingual Code-Switching Analyzer) · Alexandria National University.
            Three models compared: From-Scratch Transformer, Separate AraBERTv02-Large-Twitter, and Shared Multitask (+ Dialect Head).
          </p>
          <p>
            AI-tool disclosure: generative AI assistants were used for code refactoring, test scaffolding, and UI layout.
            All experiments, metrics, and architectural choices were run and verified by the team.
          </p>
        </div>
      </footer>
    </div>
  );
}
