"use client";

import React, { useId, useState } from "react";
import { motion } from "framer-motion";

export interface Series {
  label: string;
  values: number[];
  color: string;
  dashed?: boolean;
}

/** Build smooth monotonic-feeling cubic Bézier path through points. */
function buildSmoothPath(pts: Array<{ px: number; py: number }>): string {
  if (!pts.length) return "";
  if (pts.length === 1) return `M${pts[0].px.toFixed(1)},${pts[0].py.toFixed(1)}`;
  let d = `M${pts[0].px.toFixed(1)},${pts[0].py.toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i];
    const p1 = pts[i + 1];
    const cx = ((p0.px + p1.px) / 2).toFixed(1);
    d += ` C${cx},${p0.py.toFixed(1)} ${cx},${p1.py.toFixed(1)} ${p1.px.toFixed(1)},${p1.py.toFixed(1)}`;
  }
  return d;
}

/** 21st.dev interactive smooth SVG spline + gradient area chart with live endpoint glow. */
export function LineChart({
  title,
  subtitle,
  xs,
  series,
  yLabel = "Loss",
  height = 228,
}: {
  title: string;
  subtitle?: string;
  xs: number[];
  series: Series[];
  yLabel?: string;
  height?: number;
}) {
  const uid = useId().replace(/:/g, "");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 520;
  const H = height;
  const pad = { l: 60, r: 18, t: 20, b: 30 };
  const all = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  if (!all.length || !xs.length) return null;

  const rawMin = Math.min(...all);
  const rawMax = Math.max(...all);
  const padY = (rawMax - rawMin || 0.1) * 0.1;
  const yMin = Math.max(0, rawMin - padY);
  const yMax = rawMax + padY;
  const span = yMax - yMin || 1;
  const baseLine = H - pad.b;

  const x = (i: number) =>
    pad.l + (xs.length === 1 ? 0.5 : i / (xs.length - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (v - yMin) / span) * (H - pad.t - pad.b);
  const ticks = [0, 0.5, 1].map((t) => yMin + t * span);

  return (
    <div className="relative">
      <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="text-sm font-extrabold text-ink-900">{title}</div>
          {subtitle && <div className="text-[11px] text-ink-500">{subtitle}</div>}
        </div>
        {hoverIdx !== null && (
          <div className="rounded-lg border border-ink-900/15 bg-white/95 px-2.5 py-1 font-mono text-[11px] shadow-sm">
            <span className="font-bold text-ink-900">Ep {xs[hoverIdx]}</span>
            {series.map((s) => (
              <span key={s.label} className="ml-2.5 font-semibold" style={{ color: s.color }}>
                {s.label}: {s.values[hoverIdx]?.toFixed(4)}
              </span>
            ))}
          </div>
        )}
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          {series.map((s, si) => (
            <linearGradient key={si} id={`${uid}-grad-${si}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={s.color} stopOpacity="0.26" />
              <stop offset="100%" stopColor={s.color} stopOpacity="0.01" />
            </linearGradient>
          ))}
        </defs>

        {ticks.map((t, i) => (
          <g key={i}>
            <line
              x1={pad.l}
              x2={W - pad.r}
              y1={y(t)}
              y2={y(t)}
              stroke="#131416"
              strokeOpacity="0.08"
              strokeDasharray="3 3"
            />
            <text x={pad.l - 8} y={y(t) + 3} textAnchor="end" fontSize="9.5" fill="#6B7280" fontFamily="monospace">
              {t.toFixed(3)}
            </text>
          </g>
        ))}

        {xs.map((xv, i) => (
          <text key={i} x={x(i)} y={H - 8} textAnchor="middle" fontSize="9.5" fill="#6B7280" fontFamily="monospace">
            {xv}
          </text>
        ))}
        <text x={11} y={H / 2} transform={`rotate(-90 11 ${H / 2})`} textAnchor="middle" fontSize="9.5" fill="#6B7280" fontWeight={600}>
          {yLabel}
        </text>

        {/* Smooth area gradient for primary curves */}
        {series.map((s, si) => {
          if (s.dashed) return null;
          const pts = s.values.map((v, i) => ({ px: x(i), py: y(v) }));
          const lineD = buildSmoothPath(pts);
          const areaD = `${lineD} L${x(pts.length - 1).toFixed(1)},${baseLine} L${x(0).toFixed(1)},${baseLine} Z`;
          return <path key={`area-${si}`} d={areaD} fill={`url(#${uid}-grad-${si})`} />;
        })}

        {/* Animated smooth curves */}
        {series.map((s) => {
          const pts = s.values.map((v, i) => ({ px: x(i), py: y(v) }));
          const d = buildSmoothPath(pts);
          const last = pts[pts.length - 1];
          return (
            <g key={s.label}>
              <motion.path
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={2.75}
                strokeDasharray={s.dashed ? "6 5" : undefined}
                strokeLinecap="round"
                initial={{ pathLength: 0 }}
                animate={{ pathLength: 1 }}
                transition={{ duration: 0.85, ease: "easeOut" }}
              />
              {pts.map((pt, i) => (
                <circle
                  key={i}
                  cx={pt.px}
                  cy={pt.py}
                  r={hoverIdx === i ? 5 : 3.2}
                  fill="#FFFFFF"
                  stroke={s.color}
                  strokeWidth={2.1}
                />
              ))}
              {last && (
                <circle cx={last.px} cy={last.py} r={7} fill={s.color} fillOpacity="0.18" />
              )}
            </g>
          );
        })}

        {/* Interactive crosshair hover */}
        {hoverIdx !== null && (
          <line
            x1={x(hoverIdx)}
            x2={x(hoverIdx)}
            y1={pad.t}
            y2={baseLine}
            stroke="#131416"
            strokeOpacity="0.22"
            strokeDasharray="3 3"
          />
        )}
        {xs.map((_, i) => {
          const colW = (W - pad.l - pad.r) / Math.max(1, xs.length);
          return (
            <rect
              key={`hit-${i}`}
              x={x(i) - colW / 2}
              y={pad.t}
              width={colW}
              height={baseLine - pad.t}
              fill="transparent"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(i)}
            />
          );
        })}
      </svg>

      <div className="mt-2.5 flex flex-wrap gap-4 border-t border-ink-900/5 pt-2 text-[11px] font-semibold text-ink-700">
        {series.map((s) => (
          <span key={s.label} className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-5 rounded"
              style={{
                background: s.dashed ? "transparent" : s.color,
                borderTop: s.dashed ? `2.5px dashed ${s.color}` : undefined,
              }}
            />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}
