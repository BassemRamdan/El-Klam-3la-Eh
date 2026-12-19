"use client";

import React, { useEffect, useRef } from "react";
import { motion } from "framer-motion";

const FLOATING_GLYPHS = [
  { text: "3ayez → عايز", tone: "rgba(11, 110, 125, 0.42)" },
  { text: "كانت", tone: "rgba(19, 20, 22, 0.34)" },
  { text: "gamda", tone: "rgba(223, 83, 51, 0.45)" },
  { text: "signal", tone: "rgba(19, 20, 22, 0.34)" },
  { text: "7elw → حلو", tone: "rgba(11, 110, 125, 0.42)" },
  { text: "بجد", tone: "rgba(223, 83, 51, 0.42)" },
  { text: "msh", tone: "rgba(19, 20, 22, 0.32)" },
  { text: "كومنت", tone: "rgba(11, 110, 125, 0.4)" },
  { text: "AR ↔ EN", tone: "rgba(223, 83, 51, 0.42)" },
  { text: "movie", tone: "rgba(19, 20, 22, 0.32)" },
  { text: "7aga", tone: "rgba(11, 110, 125, 0.38)" },
  { text: "تمام", tone: "rgba(223, 83, 51, 0.38)" },
];

const BEAM_PATHS = [
  "M -120 90 C 260 15, 580 245, 1540 70",
  "M -100 260 C 320 410, 790 85, 1560 310",
  "M -140 490 C 360 350, 840 660, 1540 470",
  "M -90 690 C 430 560, 920 820, 1560 620",
  "M 180 -60 C 320 280, 620 520, 940 940",
];

/**
 * Crisp 60fps kinetic canvas calibrated for the Stone / Obsidian / Cerulean Teal / Swiss Vermilion palette.
 */
export function AnimatedCanvasBg() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId = 0;
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);
    let t = 0;
    const pointer = { x: width * 0.5, y: height * 0.35, active: false };

    const handleResize = () => {
      if (!canvas) return;
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    };
    const handleMove = (e: MouseEvent) => {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.active = true;
    };
    const handleLeave = () => {
      pointer.active = false;
    };

    window.addEventListener("resize", handleResize);
    window.addEventListener("mousemove", handleMove, { passive: true });
    window.addEventListener("mouseleave", handleLeave);

    const nodes = Array.from({ length: 30 }, (_, i) => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.45,
      vy: (Math.random() - 0.5) * 0.38,
      depth: 0.65 + (i % 3) * 0.35,
      r: 2 + (i % 3) * 1.1,
      label: i % 2 === 0 ? FLOATING_GLYPHS[(i / 2) % FLOATING_GLYPHS.length].text : "",
      color: FLOATING_GLYPHS[i % FLOATING_GLYPHS.length].tone,
    }));

    const meteors = Array.from({ length: 7 }, (_, i) => ({
      x: (width / 7) * i + Math.random() * 140,
      y: Math.random() * height,
      len: 75 + (i % 3) * 45,
      speed: 1.7 + (i % 3) * 0.65,
      color: i % 2 === 0 ? "#0B6E7D" : "#DF5333",
    }));

    const render = () => {
      t += 0.012;
      ctx.clearRect(0, 0, width, height);

      const waveConfigs = [
        { amp: 24, freq: 0.0042, speed: 1.0, base: 0.28, color: "rgba(11, 110, 125, 0.14)" },
        { amp: 32, freq: 0.0034, speed: -0.75, base: 0.54, color: "rgba(223, 83, 51, 0.13)" },
        { amp: 18, freq: 0.0055, speed: 1.35, base: 0.78, color: "rgba(19, 20, 22, 0.08)" },
      ];
      for (const w of waveConfigs) {
        ctx.beginPath();
        ctx.strokeStyle = w.color;
        ctx.lineWidth = 1.35;
        const baseY = height * w.base;
        for (let x = 0; x <= width; x += 22) {
          const y =
            baseY +
            Math.sin(x * w.freq + t * w.speed) * w.amp +
            Math.cos(x * w.freq * 0.5 - t * 0.6) * (w.amp * 0.45);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      for (const m of meteors) {
        m.x += m.speed;
        m.y += m.speed * 0.52;
        if (m.x > width + 180 || m.y > height + 180) {
          m.x = Math.random() * width * 0.65 - 140;
          m.y = -80 - Math.random() * 120;
        }
        const grad = ctx.createLinearGradient(m.x, m.y, m.x - m.len, m.y - m.len * 0.52);
        grad.addColorStop(0, m.color);
        grad.addColorStop(1, "rgba(247, 246, 242, 0)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.8;
        ctx.globalAlpha = 0.34;
        ctx.beginPath();
        ctx.moveTo(m.x, m.y);
        ctx.lineTo(m.x - m.len, m.y - m.len * 0.52);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        a.x += a.vx * a.depth;
        a.y += a.vy * a.depth;

        if (pointer.active) {
          const dxp = a.x - pointer.x;
          const dyp = a.y - pointer.y;
          const dp = Math.hypot(dxp, dyp);
          if (dp < 165 && dp > 1) {
            const push = ((165 - dp) / 165) * 1.15;
            a.x += (dxp / dp) * push;
            a.y += (dyp / dp) * push;
          }
        }

        if (a.x < -70) a.x = width + 70;
        if (a.x > width + 70) a.x = -70;
        if (a.y < -40) a.y = height + 40;
        if (a.y > height + 40) a.y = -40;

        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 175) {
            const alpha = (1 - dist / 175) * 0.16;
            ctx.strokeStyle =
              (i + j) % 3 === 0 ? `rgba(223, 83, 51, ${alpha.toFixed(3)})` : `rgba(11, 110, 125, ${alpha.toFixed(3)})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }

        if (pointer.active) {
          const distP = Math.hypot(a.x - pointer.x, a.y - pointer.y);
          if (distP < 210) {
            ctx.strokeStyle = `rgba(11, 110, 125, ${((1 - distP / 210) * 0.28).toFixed(3)})`;
            ctx.lineWidth = 1.15;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(pointer.x, pointer.y);
            ctx.stroke();
          }
        }
      }

      ctx.font = "700 12px var(--font-sans), ui-sans-serif, system-ui, sans-serif";
      for (const n of nodes) {
        ctx.fillStyle = n.color;
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fill();
        if (n.label) {
          ctx.fillText(n.label, n.x + 9, n.y + 4);
        }
      }

      animId = requestAnimationFrame(render);
    };

    render();
    return () => {
      window.removeEventListener("resize", handleResize);
      window.removeEventListener("mousemove", handleMove);
      window.removeEventListener("mouseleave", handleLeave);
      cancelAnimationFrame(animId);
    };
  }, []);

  return (
    <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden">
      <div className="dot-grid-fade absolute inset-0" />

      <svg aria-hidden className="pointer-events-none fixed inset-0 h-full w-full opacity-[0.025] mix-blend-multiply">
        <filter id="eklam-paper-grain">
          <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" stitchTiles="stitch" />
        </filter>
        <rect width="100%" height="100%" filter="url(#eklam-paper-grain)" />
      </svg>

      {/* Luminous cerulean teal + warm vermilion ambient glows */}
      <motion.div
        animate={{ x: [0, 56, -24, 0], y: [0, -34, 24, 0], scale: [1, 1.12, 0.94, 1] }}
        transition={{ duration: 18, repeat: Infinity, ease: "easeInOut" }}
        className="absolute -left-24 -top-24 h-[36rem] w-[36rem] rounded-full bg-sage-300/25 blur-3xl"
      />
      <motion.div
        animate={{ x: [0, -54, 26, 0], y: [0, 32, -26, 0], scale: [1, 0.92, 1.1, 1] }}
        transition={{ duration: 21, repeat: Infinity, ease: "easeInOut" }}
        className="absolute -right-24 top-10 h-[34rem] w-[34rem] rounded-full bg-clay-200/35 blur-3xl"
      />

      <svg
        viewBox="0 0 600 600"
        className="absolute -right-36 -top-36 h-[560px] w-[560px] opacity-25"
        aria-hidden="true"
      >
        <motion.circle
          cx="300"
          cy="300"
          r="250"
          stroke="#0B6E7D"
          strokeWidth="1.2"
          strokeDasharray="10 14"
          fill="none"
          animate={{ rotate: 360 }}
          transition={{ duration: 48, repeat: Infinity, ease: "linear" }}
          style={{ transformOrigin: "300px 300px" }}
        />
        <motion.circle
          cx="300"
          cy="300"
          r="185"
          stroke="#DF5333"
          strokeWidth="1"
          strokeDasharray="5 12"
          fill="none"
          animate={{ rotate: -360 }}
          transition={{ duration: 36, repeat: Infinity, ease: "linear" }}
          style={{ transformOrigin: "300px 300px" }}
        />
      </svg>

      <svg
        viewBox="0 0 1440 860"
        preserveAspectRatio="none"
        className="absolute inset-0 h-full w-full opacity-90"
      >
        <defs>
          <linearGradient id="bg-beam-sage" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#0B6E7D" stopOpacity="0" />
            <stop offset="50%" stopColor="#0B6E7D" stopOpacity="0.62" />
            <stop offset="100%" stopColor="#7DD3DC" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="bg-beam-clay" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#DF5333" stopOpacity="0" />
            <stop offset="50%" stopColor="#DF5333" stopOpacity="0.55" />
            <stop offset="100%" stopColor="#FAD9CF" stopOpacity="0" />
          </linearGradient>
        </defs>
        {BEAM_PATHS.map((d, idx) => (
          <g key={d}>
            <path d={d} fill="none" stroke="#131416" strokeOpacity="0.06" strokeWidth="1.2" />
            <motion.path
              d={d}
              fill="none"
              stroke={idx % 2 === 0 ? "url(#bg-beam-sage)" : "url(#bg-beam-clay)"}
              strokeWidth="2.6"
              strokeLinecap="round"
              strokeDasharray="210 960"
              animate={{ strokeDashoffset: [1170, -1170] }}
              transition={{ duration: 7.5 + idx * 1.6, repeat: Infinity, ease: "linear", delay: idx * 0.9 }}
            />
          </g>
        ))}
      </svg>

      <canvas ref={canvasRef} className="h-full w-full" />
    </div>
  );
}
