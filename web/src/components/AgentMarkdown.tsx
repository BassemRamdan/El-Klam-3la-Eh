"use client";

import React from "react";

const ARABIC_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/g;
const LATIN_CHAR_RE = /[A-Za-z]/g;

function detectDirection(text: string): "rtl" | "ltr" {
  const ar = (text.match(ARABIC_CHAR_RE) ?? []).length;
  const en = (text.match(LATIN_CHAR_RE) ?? []).length;
  return ar >= Math.max(2, en * 0.35) ? "rtl" : "ltr";
}

function renderInline(rawText: string, keyPrefix: string): React.ReactNode[] {
  // Normalize accidental spaces inside ** ... ** or dangling malformed asterisks
  const text = rawText.replace(/\*\*([^*]+?)\*\*/g, "**$1**");
  const tokenRe = /(`[^`\n]+`|\*\*[^*\n]+?\*\*|\[[1-9]\d?\])/g;
  const out: React.ReactNode[] = [];
  let last = 0;
  let match: RegExpExecArray | null;
  let idx = 0;

    // Normalize literal <br> / <br/> breaks sometimes output inside markdown table cells
    const linesOfCell = (s: string) => s.split(/<br\s*\/?>/gi);
    const pushPlain = (segment: string) => {
      const cleaned = segment.replace(/\*\*/g, "");
      if (!cleaned) return;
      const parts = linesOfCell(cleaned);
      parts.forEach((part, pi) => {
        if (pi > 0) out.push(<br key={`${keyPrefix}-br-${idx++}`} />);
        if (part) out.push(<React.Fragment key={`${keyPrefix}-t-${idx++}`}>{part}</React.Fragment>);
      });
    };

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > last) {
      pushPlain(text.slice(last, match.index));
    }
    const tok = match[0];
    if (tok.startsWith("`") && tok.endsWith("`")) {
      const inner = tok.slice(1, -1);
      const arrowParts = inner.split(/\s*(?:->|→)\s*/);
      out.push(
        <code
          key={`${keyPrefix}-c-${idx++}`}
          dir="ltr"
          style={{ unicodeBidi: "isolate" }}
          className="mx-0.5 inline-flex items-center gap-1 rounded border border-ink-900/12 bg-white/95 px-1.5 py-0.5 font-mono text-[12px] font-semibold text-sage-600 align-baseline"
        >
          {arrowParts.length === 2 ? (
            <>
              <bdi dir="auto">{arrowParts[0]}</bdi>
              <span aria-hidden="true">→</span>
              <bdi dir="auto">{arrowParts[1]}</bdi>
            </>
          ) : (
            inner
          )}
        </code>
      );
    } else if (tok.startsWith("**") && tok.endsWith("**")) {
      const inner = tok.slice(2, -2).trim();
      out.push(
        <strong key={`${keyPrefix}-b-${idx++}`} className="font-extrabold text-ink-900">
          {renderInlineInnerCode(inner, `${keyPrefix}-bi-${idx}`)}
        </strong>
      );
    } else if (/^\[[1-9]\d?\]$/.test(tok)) {
      out.push(
        <span
          key={`${keyPrefix}-ref-${idx++}`}
          dir="ltr"
          className="mx-0.5 inline-flex items-center rounded bg-sage-500/15 px-1.5 py-0.5 font-mono text-[10.5px] font-extrabold text-sage-600 align-baseline"
        >
          {tok}
        </span>
      );
    }
    last = tokenRe.lastIndex;
  }

  if (last < text.length) {
    pushPlain(text.slice(last));
  }
  return out;
}

function renderInlineInnerCode(text: string, keyPrefix: string): React.ReactNode[] {
  const parts = text.split(/(`[^`\n]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code
          key={`${keyPrefix}-${i}`}
          dir="ltr"
          className="mx-0.5 inline-block rounded border border-ink-900/12 bg-white/95 px-1.5 py-0.5 font-mono text-[12px] font-semibold text-sage-600"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return (
      <bdi key={`${keyPrefix}-${i}`} dir="auto">
        {part.replace(/\*\*/g, "")}
      </bdi>
    );
  });
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trimmed);
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

export function AgentMarkdown({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${i}`} className="my-2 border-ink-900/10" />);
      i++;
      continue;
    }

    // Headings (#, ##, ###, ####), stripping redundant wrapping **...**
    const headingMatch = trimmed.match(/^(#{1,4})\s*(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingText = headingMatch[2].replace(/^\*\*(.+?)\*\*$/, "$1").trim();
      const dir = detectDirection(headingText);
      const sizeCls =
        level <= 2
          ? "mt-2 text-base font-extrabold text-ink-900"
          : "mt-2 text-[14.5px] font-extrabold text-sage-600";
      blocks.push(
        <h4 key={`h-${i}`} dir={dir} className={`${sizeCls} leading-snug`}>
          {renderInline(headingText, `h-${i}`)}
        </h4>
      );
      i++;
      continue;
    }

    // Markdown table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(trimmed);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|") && !isTableSeparator(lines[i])) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const tableText = headers.join(" ") + " " + rows.flat().join(" ");
      const tableDir = detectDirection(tableText);
      blocks.push(
        <div
          key={`tbl-${i}`}
          dir={tableDir}
          className="my-2 overflow-x-auto rounded-xl border border-ink-900/12 bg-white shadow-2xs"
        >
          <table className="w-full text-start text-xs">
            <thead className="border-b border-ink-900/10 bg-sand-200/75 text-ink-900">
              <tr>
                {headers.map((h, hi) => (
                  <th key={hi} className="px-3 py-2 font-extrabold whitespace-nowrap">
                    {renderInline(h, `th-${i}-${hi}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-ink-900/8">
              {rows.map((row, ri) => (
                <tr key={ri} className="hover:bg-sand-100/70">
                  {headers.map((_, ci) => (
                    <td key={ci} className="px-3 py-2 text-ink-800 align-top leading-relaxed">
                      {renderInline(row[ci] ?? "", `td-${i}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Bulleted or ordered list
    const isUl = /^[-*•]\s+/.test(trimmed);
    const isOl = /^\d+[.)]\s+/.test(trimmed);
    if (isUl || isOl) {
      const items: { marker: string; body: string }[] = [];
      while (i < lines.length) {
        const cur = lines[i].trim();
        const ulM = cur.match(/^[-*•]\s+(.+)$/);
        const olM = cur.match(/^(\d+[.)])\s+(.+)$/);
        if (isUl && ulM) {
          items.push({ marker: "•", body: ulM[1] });
          i++;
        } else if (isOl && olM) {
          items.push({ marker: olM[1], body: olM[2] });
          i++;
        } else {
          break;
        }
      }
      const listDir = detectDirection(items.map((x) => x.body).join(" "));
      blocks.push(
        <ul key={`list-${i}`} dir={listDir} className="my-1.5 space-y-1.5">
          {items.map((it, li) => (
            <li key={li} className="flex items-start gap-2 text-sm leading-relaxed text-ink-800">
              <span
                dir="ltr"
                className={`mt-0.5 shrink-0 font-mono text-xs font-extrabold ${
                  isOl ? "text-sage-600" : "text-clay-500"
                }`}
              >
                {it.marker}
              </span>
              <span className="min-w-0 flex-1">{renderInline(it.body, `li-${i}-${li}`)}</span>
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Plain paragraph (collect contiguous non-empty text lines)
    const paraLines: string[] = [];
    while (i < lines.length) {
      const cur = lines[i].trim();
      if (
        !cur ||
        /^#{1,4}\s+/.test(cur) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(cur) ||
        /^[-*•]\s+/.test(cur) ||
        /^\d+[.)]\s+/.test(cur) ||
        (cur.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(cur);
      i++;
    }
    const paraText = paraLines.join(" ");
    const pDir = detectDirection(paraText);
    blocks.push(
      <p key={`p-${i}`} dir={pDir} className="text-sm leading-relaxed text-ink-900">
        {renderInline(paraText, `p-${i}`)}
      </p>
    );
  }

  return <div className="space-y-2">{blocks}</div>;
}
