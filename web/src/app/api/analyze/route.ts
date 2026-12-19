import { NextRequest, NextResponse } from "next/server";
import { analyzeServerless } from "@/lib/serverlessAnalyzer";

export const dynamic = "force-dynamic";

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const text = String(body?.text ?? "").trim();
    if (!text) {
      return NextResponse.json({ error: "Please enter a non-empty sentence." }, { status: 400 });
    }

    const remoteUrl = process.env.INFERENCE_API_URL;
    if (remoteUrl) {
      try {
        const res = await fetch(`${remoteUrl.replace(/\/$/, "")}/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
          signal: AbortSignal.timeout(8000),
        });
        if (res.ok) {
          const data = await res.json();
          return NextResponse.json({ backend: "pytorch-gpu-api", ...data });
        }
      } catch {
        // Fall back cleanly to Vercel serverless engine if external GPU backend is offline
      }
    }

    return NextResponse.json(analyzeServerless(text));
  } catch (err) {
    return NextResponse.json({ error: String(err) }, { status: 500 });
  }
}
