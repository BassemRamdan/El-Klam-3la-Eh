"use client";

import React, { useId, useState } from "react";
import { motion } from "framer-motion";
import { SpotlightCard } from "./ui21st";

export interface BarGroup {
  category: string;
  values: Array<{ label: string; value: number; color: string }>;
}

/** 21st.dev / Tremor-inspired animated grouped vertical SVG bar chart with gradient fills & hover band. */
export function GroupedBarChart({
  title,
  subtitle,
  groups,
  valueFormat = (v) => v.toLocaleString(),
  height = 232,
}: {
  title: string;
  subtitle?: string;
  groups: BarGroup[];
  valueFormat?: (v: number) => string;
  height?: number;
}) {
  const uid = useId().replace(/:/g, "");
  const [hover, setHover] = useState<{ gi: number; cat: string; label: string; val: number; color: string } | null>(null);
  if (!groups.length) return null;

  const W = 540;
  const H = height;
  const pad = { l: 50, r: 14, t: 22, b: 36 };
  const maxVal = Math.max(1e-6, ...groups.flatMap((g) => g.values.map((v) => v.value))) * 1.12;
  const chartH = H - pad.t - pad.b;
  const chartW = W - pad.l - pad.r;
  const groupW = chartW / groups.length;
  const seriesLabels = groups[0]?.values ?? [];
  const innerGap = 5;
  const barW = Math.min(28, Math.max(9, (groupW * 0.72 - innerGap * (seriesLabels.length - 1)) / Math.max(1, seriesLabels.length)));

  return (
    <SpotlightCard hover={false} className="flex flex-col justify-between">
      <div>
        <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            <h3 className="text-sm font-extrabold text-ink-900">{title}</h3>
            {subtitle && <p className="mt-0.5 text-[11px] text-ink-500">{subtitle}</p>}
          </div>
          {hover && (
            <motion.div
              initial={{ opacity: 0, scale: 0.94 }}
              animate={{ opacity: 1, scale: 1 }}
              className="rounded-lg border border-ink-900/15 bg-white/95 px-2.5 py-1 text-[11px] font-semibold shadow-sm"
            >
              <span className="text-ink-500">{hover.cat} · </span>
              <span style={{ color: hover.color }}>{hover.label}: </span>
              <span className="font-mono font-bold text-ink-900">{valueFormat(hover.val)}</span>
            </motion.div>
          )}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible" onMouseLeave={() => setHover(null)}>
          <defs>
            {seriesLabels.map((s, si) => (
              <linearGradient key={si} id={`${uid}-bar-${si}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={s.color} stopOpacity="0.98" />
                <stop offset="100%" stopColor={s.color} stopOpacity="0.58" />
              </linearGradient>
            ))}
          </defs>

          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const v = maxVal * t;
            const yy = pad.t + (1 - t) * chartH;
            return (
              <g key={t}>
                <line
                  x1={pad.l}
                  x2={W - pad.r}
                  y1={yy}
                  y2={yy}
                  stroke="#131416"
                  strokeOpacity={t === 0 ? "0.14" : "0.07"}
                  strokeDasharray={t === 0 ? undefined : "3 3"}
                />
                {(t === 0 || t === 0.5 || t === 1) && (
                  <text x={pad.l - 8} y={yy + 3} textAnchor="end" fontSize="9.5" fill="#6B7280" fontFamily="monospace">
                    {v >= 1000 ? `${(v / 1000).toFixed(1)}k` : valueFormat(Number(v.toFixed(2)))}
                  </text>
                )}
              </g>
            );
          })}

          {groups.map((g, gi) => {
            const gx = pad.l + gi * groupW + groupW / 2;
            const totalBarsW = g.values.length * barW + (g.values.length - 1) * innerGap;
            const startX = gx - totalBarsW / 2;
            const isHoveredGroup = hover?.gi === gi;
            return (
              <g key={g.category}>
                {isHoveredGroup && (
                  <rect
                    x={pad.l + gi * groupW + 4}
                    y={pad.t}
                    width={groupW - 8}
                    height={chartH}
                    rx={8}
                    fill="#131416"
                    fillOpacity="0.035"
                  />
                )}
                {g.values.map((item, vi) => {
                  const bh = Math.max(3, (item.value / maxVal) * chartH);
                  const bx = startX + vi * (barW + innerGap);
                  const by = pad.t + chartH - bh;
                  const active = hover?.gi === gi && hover?.label === item.label;
                  return (
                    <g key={item.label}>
                      <motion.rect
                        x={bx}
                        width={barW}
                        rx={5}
                        fill={`url(#${uid}-bar-${vi})`}
                        initial={{ height: 0, y: pad.t + chartH }}
                        animate={{ height: bh, y: by }}
                        transition={{ duration: 0.55, delay: gi * 0.04 + vi * 0.03, ease: [0.22, 1, 0.36, 1] }}
                        style={{ opacity: hover && !active ? 0.65 : 1 }}
                        className="cursor-pointer transition-opacity"
                        onMouseEnter={() =>
                          setHover({ gi, cat: g.category, label: item.label, val: item.value, color: item.color })
                        }
                      />
                      {active && (
                        <text
                          x={bx + barW / 2}
                          y={by - 5}
                          textAnchor="middle"
                          fontSize="9"
                          fontWeight={700}
                          fill="#131416"
                          fontFamily="monospace"
                        >
                          {item.value >= 1000 ? `${(item.value / 1000).toFixed(1)}k` : valueFormat(item.value)}
                        </text>
                      )}
                    </g>
                  );
                })}
                <text
                  x={gx}
                  y={H - 12}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill={isHoveredGroup ? "#131416" : "#6B7280"}
                  fontWeight={isHoveredGroup ? 800 : 600}
                >
                  {g.category}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {seriesLabels.length > 1 && (
        <div className="mt-2 flex flex-wrap gap-4 border-t border-ink-900/5 pt-2.5 text-[11px] font-semibold text-ink-700">
          {seriesLabels.map((s) => (
            <span key={s.label} className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
    </SpotlightCard>
  );
}

/** Interactive animated proportion bar for distributions like AR/EN/OTHER_NE or language mix. */
export function ProportionStrip({
  title,
  items,
}: {
  title: string;
  items: Array<{ label: string; count: number; color: string }>;
}) {
  const total = Math.max(1, items.reduce((a, b) => a + b.count, 0));
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-bold text-ink-900">{title}</span>
        <span className="font-mono font-bold text-ink-500">{total.toLocaleString()} total</span>
      </div>
      <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-sand-200 p-[1px]">
        {items.map((it, idx) => {
          const pct = (it.count / total) * 100;
          return (
            <motion.div
              key={it.label}
              initial={{ width: 0 }}
              animate={{ width: `${pct}%` }}
              transition={{ duration: 0.65, delay: idx * 0.06, ease: "easeOut" }}
              style={{ backgroundColor: it.color }}
              className="first:rounded-l-full last:rounded-r-full"
              title={`${it.label}: ${it.count.toLocaleString()} (${pct.toFixed(1)}%)`}
            />
          );
        })}
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-700">
        {items.map((it) => (
          <span key={it.label} className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: it.color }} />
            <b>{it.label}</b>: {it.count.toLocaleString()} ({((it.count / total) * 100).toFixed(1)}%)
          </span>
        ))}
      </div>
    </div>
  );
}

/** Interactive frosted heatmap replacing static white-background confusion matrix PNGs. */
export function ConfusionMatrixCard({
  title,
  block,
}: {
  title: string;
  block: {
    accuracy: number;
    macro_f1: number;
    labels: string[];
    confusion_matrix: number[][];
  };
}) {
  const [cellInfo, setCellInfo] = useState<string | null>(null);
  if (!block) return null;
  const { labels, confusion_matrix: cm, accuracy, macro_f1 } = block;

  return (
    <SpotlightCard hover={false} className="!p-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h4 className="text-sm font-extrabold text-ink-900">{title}</h4>
          <div className="mt-0.5 font-mono text-[11px] text-ink-500">
            Acc <b className="text-ink-900">{accuracy.toFixed(4)}</b> · Macro-F1{" "}
            <b className="text-sage-600">{macro_f1.toFixed(4)}</b>
          </div>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-4 gap-1.5 text-center text-[11px]">
        <div className="flex items-center justify-center font-mono text-[10px] font-bold text-ink-400">Gold \ Pred</div>
        {labels.map((l) => (
          <div key={`col-${l}`} className="truncate rounded-lg bg-sand-200/80 py-1 font-bold text-ink-700">
            {l}
          </div>
        ))}

        {cm.map((row, i) => {
          const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0));
          return (
            <React.Fragment key={`row-${labels[i]}`}>
              <div className="flex items-center justify-center rounded-lg bg-sand-200/80 px-1 font-bold text-ink-700">
                {labels[i]}
              </div>
              {row.map((val, j) => {
                const ratio = val / rowSum;
                const isDiag = i === j;
                const bg = isDiag
                  ? `rgba(11, 110, 125, ${(0.18 + ratio * 0.78).toFixed(2)})`
                  : `rgba(223, 83, 51, ${(ratio * 0.65).toFixed(2)})`;
                const textColor = isDiag && ratio > 0.5 ? "#FFFFFF" : "#131416";
                return (
                  <motion.div
                    key={`${i}-${j}`}
                    whileHover={{ scale: 1.05 }}
                    onMouseEnter={() =>
                      setCellInfo(`Gold ${labels[i]} → Pred ${labels[j]}: ${val.toLocaleString()} (${(ratio * 100).toFixed(1)}%)`)
                    }
                    onMouseLeave={() => setCellInfo(null)}
                    className="cursor-default rounded-lg border border-ink-900/5 py-2 transition"
                    style={{ backgroundColor: bg, color: textColor }}
                  >
                    <div className="font-mono text-xs font-extrabold">{val.toLocaleString()}</div>
                    <div className="text-[9.5px] opacity-80">{(ratio * 100).toFixed(1)}%</div>
                  </motion.div>
                );
              })}
            </React.Fragment>
          );
        })}
      </div>

      <div className="mt-2.5 h-4 font-mono text-[10.5px] font-medium text-ink-500">
        {cellInfo ?? "Hover any cell to inspect exact row share."}
      </div>
    </SpotlightCard>
  );
}
