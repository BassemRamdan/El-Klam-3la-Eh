/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      // Crisp 4-color architectural palette:
      // Gallery Stone (#F7F6F2), Carbon Obsidian (#131416), Mediterranean Cerulean Teal (#0B6E7D), Swiss Vermilion (#DF5333)
      colors: {
        sand: { 50: "#FFFFFF", 100: "#F7F6F2", 200: "#EFECE4", 300: "#DDD9CE" },
        sage: { 200: "#C5EBEE", 300: "#7DD3DC", 400: "#14919B", 500: "#0B6E7D", 600: "#08525E" },
        ink: { 900: "#131416", 800: "#1E2024", 700: "#3F434A", 500: "#6B7280", 400: "#9CA3AF" },
        clay: { 100: "#FDF0EC", 200: "#FAD9CF", 400: "#EE7A5E", 500: "#DF5333", 600: "#B93B1E" },
      },
      keyframes: {
        floaty: { "0%,100%": { transform: "translateY(0)" }, "50%": { transform: "translateY(-10px)" } },
        shimmer: { "0%": { backgroundPosition: "0% 50%" }, "100%": { backgroundPosition: "200% 50%" } },
        "border-spin": { "0%": { transform: "rotate(0deg)" }, "100%": { transform: "rotate(360deg)" } },
        pulseSoft: { "0%,100%": { opacity: "0.45", transform: "scale(1)" }, "50%": { opacity: "0.9", transform: "scale(1.06)" } },
      },
      animation: {
        floaty: "floaty 6s ease-in-out infinite",
        shimmer: "shimmer 6s linear infinite",
        "border-spin": "border-spin 7s linear infinite",
        "pulse-soft": "pulseSoft 4s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
