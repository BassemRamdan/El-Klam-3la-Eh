"use client";

import React, { useEffect, useRef, useState } from "react";
import { animate, motion, useInView } from "framer-motion";

export function Reveal({
  children,
  delay = 0,
  className = "",
}: {
  children: React.ReactNode;
  delay?: number;
  className?: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.01 }}
      transition={{ duration: 0.45, delay, ease: [0.22, 1, 0.36, 1] }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export function Counter({
  value,
  decimals = 0,
  suffix = "",
  className = "",
}: {
  value: number;
  decimals?: number;
  suffix?: string;
  className?: string;
}) {
  const ref = useRef<HTMLSpanElement | null>(null);
  const inView = useInView(ref, { once: true });
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    if (!inView) return;
    const controls = animate(0, value, {
      duration: 1.4,
      ease: "easeOut",
      onUpdate: (v) => setDisplay(v),
    });
    return () => controls.stop();
  }, [inView, value]);

  return (
    <span ref={ref} className={className}>
      {display.toLocaleString(undefined, {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })}
      {suffix}
    </span>
  );
}

export function SectionTitle({
  eyebrow,
  title,
  subtitle,
}: {
  eyebrow: string;
  title: string;
  subtitle?: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
      className="mb-7"
    >
      <div className="text-xs font-bold uppercase tracking-[0.2em] text-sage-500">{eyebrow}</div>
      <h2 className="mt-1.5 text-2xl font-extrabold tracking-tight text-ink-900 sm:text-3xl">{title}</h2>
      {subtitle && <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-500">{subtitle}</p>}
    </motion.div>
  );
}

export function Card({
  children,
  className = "",
  hover = true,
}: {
  children: React.ReactNode;
  className?: string;
  hover?: boolean;
}) {
  return (
    <motion.div
      whileHover={hover ? { y: -3 } : undefined}
      transition={{ type: "spring", stiffness: 300, damping: 22 }}
      className={`glass rounded-2xl p-5 ${className}`}
    >
      {children}
    </motion.div>
  );
}

/** Animated horizontal bar used for metrics (0..1). */
export function MetricBar({
  label,
  value,
  note,
  tone = "teal",
}: {
  label: string;
  value: number;
  note?: string;
  tone?: "teal" | "slate" | "sand" | "clay";
}) {
  const color =
    tone === "teal"
      ? "bg-gradient-to-r from-sage-500 to-sage-400"
      : tone === "slate"
      ? "bg-gradient-to-r from-ink-900 to-ink-700"
      : tone === "clay"
      ? "bg-gradient-to-r from-clay-600 to-clay-400"
      : "bg-sage-300";
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between text-xs">
        <span className="font-semibold text-ink-800">{label}</span>
        <span className="font-mono font-bold text-ink-700">{value.toFixed(4)}</span>
      </div>
      <div className="h-2.5 overflow-hidden rounded-full bg-sand-200 p-[1px]">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }}
          transition={{ duration: 0.75, ease: "easeOut" }}
          className={`h-full rounded-full ${color}`}
        />
      </div>
      {note && <div className="text-[11px] text-ink-500">{note}</div>}
    </div>
  );
}

export function ChartImage({ src, caption }: { src: string; caption: string }) {
  return (
    <Card className="overflow-hidden !p-3">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={caption} className="w-full rounded-xl bg-white" loading="lazy" />
      <div className="mt-2 px-1 text-xs font-medium text-ink-500">{caption}</div>
    </Card>
  );
}

export function tagStyle(tag: string): string {
  if (tag === "AR") return "bg-sage-500/15 text-sage-600 border-sage-500/40";
  if (tag === "EN") return "bg-ink-900/10 text-ink-900 border-ink-900/30";
  return "bg-clay-100 text-clay-600 border-clay-400/50";
}

export function sentStyle(sent?: string | null): string {
  if (sent === "Positive") return "bg-sage-500 text-white";
  if (sent === "Negative") return "bg-clay-600 text-white";
  if (sent === "Neutral") return "bg-sand-300 text-ink-900";
  return "bg-sand-200 text-ink-500";
}
