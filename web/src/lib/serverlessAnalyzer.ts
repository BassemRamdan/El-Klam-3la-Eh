import extendedLexiconRaw from "./arabizi_lexicon.json";
import sentimentWeightsRaw from "./lightweight_sentiment.json";

const EXTENDED_LEXICON = extendedLexiconRaw as Record<string, string>;
const SENT_MODEL = sentimentWeightsRaw as {
  classes: string[];
  intercept: number[];
  weights: Record<string, number[]>;
};

const CURATED_FRANCO: Record<string, string> = {
  "3ayez": "عايز", "3aiz": "عايز", "3ayza": "عايزة", "3aiza": "عايزة",
  "3ayzin": "عايزين", "3andi": "عندي", "3andak": "عندك", "3ala": "على",
  "3ashan": "عشان", "3shan": "عشان", "3amel": "عامل", "3amla": "عاملة",
  "3arabi": "عربي", "7abibi": "حبيبي", "7abibti": "حبيبتي", "7elw": "حلو",
  "7elwa": "حلوة", "7aga": "حاجة", "7agat": "حاجات", "7ad": "حد",
  "5alas": "خلاص", "5ales": "خالص", "2alb": "قلب", "2albi": "قلبي",
  "2awi": "قوي", "9alam": "قلم", "e7na": "احنا", "ya3ni": "يعني",
  "fe3lan": "فعلا", "sa3at": "ساعات", "kwayes": "كويس", "kwayesa": "كويسة",
  "gamda": "جامدة", "gamed": "جامد", "gedan": "جدا", "gedn": "جدا",
  "keda": "كدا", "awi": "اوي", "bgd": "بجد", "msh": "مش", "mesh": "مش",
  "enta": "انت", "enti": "انتي", "bardo": "برضو", "sho8l": "شغل",
  "mabsoot": "مبسوط", "za3lan": "زعلان", "tamam": "تمام",
};

const FULL_FRANCO: Record<string, string> = { ...EXTENDED_LEXICON, ...CURATED_FRANCO };

const DIGIT_MAP: Record<string, string> = {
  "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ق",
};

const ARABIC_TO_ENGLISH: Record<string, string> = {
  "كومنت": "comment", "كومنتات": "comments", "موفي": "movie", "لايك": "like",
  "لايكات": "likes", "شير": "share", "فيلم": "film", "فيديو": "video",
  "سيرفر": "server", "اونلاين": "online", "ابلكيشن": "application", "موبايل": "mobile",
  "جيم": "game", "جروب": "group", "بوست": "post", "اكونت": "account",
  "لينك": "link", "كورس": "course", "بروجكت": "project", "تيم": "team",
};

const SPECIAL_TOKENS = new Set(["<URL>", "<USER>", "<PAD>", "<UNK>"]);
const TOKEN_RE = /<[A-Z]+>|[\u0600-\u06FF]+|[A-Za-z0-9]*[A-Za-z][A-Za-z0-9']*|\d+|[^\w\s]/g;

export function cleanText(input: string): string {
  return String(input || "")
    .replace(/(?:https?:\/\/|www\.)\S+/gi, "<URL>")
    .replace(/(^|[^\w])@[A-Za-z0-9_]+/g, "$1<USER>")
    .replace(/\s+/g, " ")
    .trim();
}

export function tokenize(text: string): string[] {
  return text.match(TOKEN_RE) ?? [];
}

function normalizeArabicBase(word: string): string {
  return word
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/[أإآ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/([\u0600-\u06FF])\1{2,}/g, "$1");
}

function isFrancoToken(tok: string): boolean {
  const low = tok.toLowerCase();
  if (low in FULL_FRANCO) return true;
  if (/^(?=.*[A-Za-z])(?=.*[2356789])[A-Za-z0-9]+$/.test(low)) return true;
  const squeezed = low.replace(/([A-Za-z])\1{2,}/g, "$1");
  return squeezed in FULL_FRANCO;
}

export function normalizeText(text: string): string {
  const parts = text.split(/\s+/).filter(Boolean);
  const out = parts.map((rawPart) => {
    const m = rawPart.match(/^([^\w\u0600-\u06FF<]*)(.*?)([^\w\u0600-\u06FF>]*)$/);
    const prefix = m ? m[1] : "";
    const core = m ? m[2] : rawPart;
    const suffix = m ? m[3] : "";
    if (!core || SPECIAL_TOKENS.has(core)) return rawPart;

    let res = core;
    if (/[\u0600-\u06FF]/.test(core)) {
      const normAr = normalizeArabicBase(core);
      res = ARABIC_TO_ENGLISH[normAr] ?? normAr;
    } else {
      const low = core.toLowerCase().replace(/([A-Za-z])\1{2,}/g, "$1");
      if (low in FULL_FRANCO) {
        res = FULL_FRANCO[low];
      } else if (/^(?=.*[A-Za-z])(?=.*[2356789])[A-Za-z0-9]+$/.test(low)) {
        res = low.replace(/[2356789]/g, (d) => DIGIT_MAP[d] ?? d);
      }
    }
    return `${prefix}${res}${suffix}`;
  });
  return out.join(" ");
}

function softmax(logits: number[]): number[] {
  const maxVal = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function analyzeServerless(rawInput: string) {
  const cleaned = cleanText(rawInput);
  const normalized = normalizeText(cleaned);
  const rawTokens = tokenize(cleaned);
  const normTokens = tokenize(normalized);

  const lidTags = rawTokens.map((tok) => {
    if (!tok || SPECIAL_TOKENS.has(tok)) return "OTHER_NE";
    if (/[\u0600-\u06FF]/.test(tok)) return "AR";
    if (isFrancoToken(tok)) return "AR";
    if (/[A-Za-z]/.test(tok)) return "EN";
    return "OTHER_NE";
  });

  // Switch point count
  const langSeq = lidTags.filter((t) => t === "AR" || t === "EN");
  let switchPoints = 0;
  for (let i = 1; i < langSeq.length; i++) {
    if (langSeq[i] !== langSeq[i - 1]) switchPoints++;
  }

  // Sentiment logits using real trained ArSarcasm-v2 unigram/bigram weights
  const logits = [...SENT_MODEL.intercept];
  const featTokens = tokenize(normalized.toLowerCase());
  for (let i = 0; i < featTokens.length; i++) {
    const uni = featTokens[i];
    const w1 = SENT_MODEL.weights[uni];
    if (w1) {
      logits[0] += w1[0];
      logits[1] += w1[1];
      logits[2] += w1[2];
    }
    if (i + 1 < featTokens.length) {
      const bi = `${uni} ${featTokens[i + 1]}`;
      const w2 = SENT_MODEL.weights[bi];
      if (w2) {
        logits[0] += w2[0];
        logits[1] += w2[1];
        logits[2] += w2[2];
      }
    }
  }
  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }

  const sentiment = SENT_MODEL.classes[bestIdx];
  const normTags = normTokens.map((tok) => {
    if (!tok || SPECIAL_TOKENS.has(tok)) return "OTHER_NE";
    if (/[\u0600-\u06FF]/.test(tok) || isFrancoToken(tok)) return "AR";
    if (/[A-Za-z]/.test(tok)) return "EN";
    return "OTHER_NE";
  });

  return {
    backend: "vercel-serverless-m1-linear",
    raw_text: rawInput,
    cleaned_text: cleaned,
    normalized_text: normalized,
    raw_tokens: rawTokens,
    normalized_tokens: normTokens,
    switch_points: switchPoints,
    sentiment_probs: {
      Positive: Number(probs[0].toFixed(4)),
      Negative: Number(probs[1].toFixed(4)),
      Neutral: Number(probs[2].toFixed(4)),
    },
    models: {
      model1_scratch: {
        raw_text: cleaned,
        tokens: normTokens,
        lid_tags: normTags,
        normalized_text: normalized,
        sentiment: null,
        metadata: { model: "scratch_transformer", engine: "serverless-edge" },
      },
      model2_xlmr_separate: {
        raw_text: cleaned,
        tokens: rawTokens,
        lid_tags: lidTags,
        normalized_text: normalized,
        sentiment,
        metadata: { model: "xlmr_separate", engine: "serverless-edge" },
      },
      model3_xlmr_multitask: {
        raw_text: cleaned,
        tokens: normTokens,
        lid_tags: normTags,
        normalized_text: normalized,
        sentiment,
        metadata: { model: "xlmr_multitask", engine: "serverless-edge" },
      },
    },
  };
}
