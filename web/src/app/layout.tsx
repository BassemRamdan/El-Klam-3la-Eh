import type { Metadata } from "next";
import { Cairo, JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const sans = Plus_Jakarta_Sans({ subsets: ["latin"], variable: "--font-sans", weight: ["400", "500", "600", "700", "800"] });
const arabic = Cairo({ subsets: ["arabic", "latin"], variable: "--font-arabic", weight: ["500", "600", "700", "800"] });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono", weight: ["400", "600", "700"] });

export const metadata: Metadata = {
  title: "EL Klam 3la eh · الكلام على إيه — Arabic · English · Franco code-switching analyzer",
  description:
    "Word-level language identification, Franco/Arabizi normalization and sentiment analysis for mixed Arabic-English text across three compared models.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${arabic.variable} ${mono.variable}`}>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
