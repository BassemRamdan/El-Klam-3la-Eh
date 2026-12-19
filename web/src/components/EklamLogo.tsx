"use client";

import React, { useId } from "react";
import { motion } from "framer-motion";

/**
 * Custom original emblem mark + tilted wordmark for EL Klam 3la eh (الكلام على إيه).
 */
export function EklamLogo({ size = "md" }: { size?: "sm" | "md" | "lg" }) {
  const uid = useId().replace(/:/g, "");
  const isSm = size === "sm";
  const isLg = size === "lg";
  const wordSize = isLg ? "text-3xl sm:text-4xl" : isSm ? "text-lg sm:text-xl" : "text-2xl";
  const arSize = isLg ? "text-sm" : isSm ? "text-[11px]" : "text-xs";
  const iconBox = isLg ? 48 : isSm ? 34 : 40;

  return (
    <motion.div
      initial={{ opacity: 1, y: 0 }}
      whileHover={{ scale: 1.02 }}
      transition={{ type: "spring", stiffness: 320, damping: 22 }}
      className="group inline-flex items-center gap-2.5 select-none"
    >
      <motion.div
        whileHover={{ rotate: -6 }}
        transition={{ type: "spring", stiffness: 340, damping: 18 }}
        className="relative shrink-0"
      >
        <svg
          width={iconBox}
          height={iconBox}
          viewBox="0 0 44 44"
          fill="none"
          aria-hidden="true"
          className="drop-shadow-sm"
        >
          <defs>
            <linearGradient id={`${uid}-bg`} x1="0" y1="0" x2="44" y2="44" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#131416" />
              <stop offset="100%" stopColor="#0B6E7D" />
            </linearGradient>
            <linearGradient id={`${uid}-clay`} x1="16" y1="22" x2="36" y2="34" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#EE7A5E" />
              <stop offset="100%" stopColor="#DF5333" />
            </linearGradient>
          </defs>

          <rect x="2" y="2" width="40" height="40" rx="12" fill={`url(#${uid}-bg)`} />
          <rect
            x="2.75"
            y="2.75"
            width="38.5"
            height="38.5"
            rx="11.25"
            stroke="#7DD3DC"
            strokeOpacity="0.35"
            strokeWidth="1.2"
          />

          <path
            d="M 11 19 C 11 13.5, 16.5 11, 22.5 11 C 27.5 11, 31 13.6, 31 17.5 C 31 20.8, 28 22.6, 23 23.2 L 15.5 24 L 12 27.5 L 13 22 C 11.7 21.1, 11 20.1, 11 19 Z"
            fill="#FFFFFF"
          />

          <path
            d="M 20.5 26.5 C 20.5 29.8, 24 32, 28.5 32 L 32 34.5 L 31.3 30.8 C 33 29.8, 34 28.3, 34 26.2 C 34 23.5, 31.5 21.8, 27.5 21.8"
            stroke={`url(#${uid}-clay)`}
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          <rect
            x="19.5"
            y="14.7"
            width="3.4"
            height="3.4"
            rx="0.7"
            transform="rotate(45 21.2 16.4)"
            fill="#DF5333"
          />
        </svg>
      </motion.div>

      <div className="flex flex-col items-start">
        <div
          className={`${wordSize} font-extrabold italic leading-none tracking-tight text-ink-900`}
          style={{ transform: "skewX(-10deg)" }}
        >
          <span>EL Klam </span>
          <span className="text-sage-500">3la</span>
          <span className="text-clay-500"> eh</span>
        </div>

        <div
          className="mt-1 h-[2.5px] w-full rounded-full bg-gradient-to-r from-sage-500 via-clay-400 to-clay-500 transition-all duration-300 group-hover:brightness-110"
          style={{ transform: "skewX(-10deg)" }}
        />

        <div className="mt-0.5 flex w-full items-center justify-between gap-2">
          <span
            className={`${arSize} font-bold text-ink-700 tracking-normal`}
            dir="rtl"
            style={{ fontFamily: "var(--font-arabic), sans-serif" }}
          >
            الكلام على إيه
          </span>
          {!isSm && (
            <span className="rounded-full bg-sage-500/12 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-sage-600">
              CS · NLP
            </span>
          )}
        </div>
      </div>
    </motion.div>
  );
}
