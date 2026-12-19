export interface DocChunk {
  id: string;
  source: string;
  section: string;
  keywords: string[];
  content: string;
}

export interface RetrievedSource {
  id: string;
  source: string;
  section: string;
  relevance: number; // calibrated 0..1 score
  raw_bm25: number;
  matched_terms: string[];
  excerpt: string;
}

export interface RagResult {
  query: string;
  grounded: boolean;
  grounded_answer: string;
  retrieval_trace: {
    algorithm: string;
    corpus_chunks: number;
    query_tokens: string[];
    expanded_tokens: string[];
    top_confidence: number;
  };
  sources: RetrievedSource[];
}

const KNOWLEDGE_BASE: DocChunk[] = [
  {
    id: "project-complete-map",
    source: "README.md & Complete M1–M5 Project Summary",
    section: "EL Klam 3la eh End-to-End Architecture & Graduation Project Overview",
    keywords: [
      "project", "overview", "summary", "team", "members", "defense", "architecture", "pipeline",
      "m1", "m2", "m3", "m4", "m5", "option", "agent", "assistant", "help", "who", "compare", "accuracy", "parameters", "parameter",
      "مشروع", "ملخص", "مناقشه", "اعضاء", "تيم", "فريق", "انت", "مين", "بتعمل", "مساعد", "اهلا", "سلام",
    ],
    content:
      "EL Klam 3la eh (الكلام على إيه) is Alexandria National University NLP Option 1 (Cross-Lingual Code-Switching Analyzer for Arabic, English, and Franco/Arabizi). M1 (Haitham Mohamed Nour) curated 100% real human corpora (MagedSaeed + real Arabizi + ArSarcasm_v2, zero GPT text, seed=42, zero cross-split leakage) and built multi-script normalization (9,602-entry Arabizi lexicon + TF-IDF sanity baseline 0.5351). M2 (Omar Hatem) built Model 1 from scratch in pure PyTorch without nn.Transformer (3.59M params, 0.9458 LID F1). M3 (Khaled Erfan) fine-tuned Model 2 Separate AraBERTv02-Large-Twitter encoders (406.2M trainable / 742M total, 0.9984 LID F1, 0.9984 Franco Acc, 1.000 Both LID, 70.77% Sent Acc / 0.6693 Macro-F1 / 76.92% Val Acc). M4 (Bassem Ramdan) built Model 3 Shared AraBERTv02-Large-Twitter + LID + CLS+Mean Sentiment + 5-class Dialect Aux Head (204.3M trainable / 371.2M total — 49.7% saved, 0.9978 LID F1, 70.24% Sent Acc / 0.6681 F1, leading Gulf accuracy 67.60%). M5 (Adham Eid) led WordCharCNN 2x2 ablations (0.9918 F1), 3-seed checks, error analysis, 69 pytest checks, and built this Next.js/Vercel dashboard + Bonus 5.2 LLM+RAG Agent.",
  },
  {
    id: "app-live-studio",
    source: "web/README.md & Docs",
    section: "How to Use EL Klam 3la eh Live Studio & Interactive Tools",
    keywords: [
      "app", "use", "usage", "how", "live", "studio", "analyze", "analyzer", "input", "button",
      "switch", "tabs", "workbench", "chart", "ui", "interface", "feature", "features",
      "ازاي", "استخدم", "الموقع", "الابلكيشن", "تطبيق", "مميزات", "تجربه", "جمله",
    ],
    content:
      "EL Klam 3la eh offers three interactive spaces: (1) Hero Switchboard where hovering or clicking any token lets you inspect AR/EN tags and Arabizi normalization immediately; (2) Live Studio where you type any mixed Arabic, English, or Franco sentence, filter or compare Model 1, Model 2, and Model 3 side by side, inspect token-level tags, M1 diff pills (e.g., 3ayez -> عايز), and the radial AR-share gauge; and (3) Research & Defense Workbench tabs switching between Data & EDA, Model Loss Curves, Confusion Matrices, and Qualitative Explorer.",
  },
  {
    id: "app-batch-backend",
    source: "web/README.md & src/inference/api_server.py",
    section: "Batch .txt/.csv Upload, Vercel Mode & PyTorch GPU API Setup",
    keywords: [
      "batch", "upload", "csv", "txt", "file", "deploy", "vercel", "api", "server", "pytorch",
      "gpu", "inference", "fallback", "approximation", "env", "inference_api_url", "port", "8000",
      "ملف", "رفع", "باتش", "باك", "اند", "سيرفر", "توصيل",
    ],
    content:
      "Inside Live Studio's Batch Mode, click 'Choose file' to upload a .txt or .csv file (one sentence per line, up to 25 lines); each line passes through POST /api/analyze and populates a table of code-switch counts and Model 3 sentiments. When deployed to Vercel without INFERENCE_API_URL, /api/analyze automatically runs our serverless analyzer backed by M1's 9,602-entry Arabizi lexicon and ArSarcasm-v2 linear weights. Setting INFERENCE_API_URL=http://127.0.0.1:8000 (while running `python -m src.inference.api_server`) routes requests to the real trained GPU PyTorch checkpoints.",
  },
  {
    id: "business-value",
    source: "Product Overview",
    section: "MENA Customer Intelligence Value Proposition & Industry Verticals",
    keywords: [
      "business", "product", "customer", "mena", "telecom", "fintech", "ecommerce", "brand",
      "roi", "savings", "ticket", "triage", "api", "support",
      "فكره", "بزنس", "شغل", "شركات", "عملاء", "فايده",
    ],
    content:
      "Standard English or MSA sentiment models fail on MENA social comments because they drop Egyptian Franco/Arabizi words as <UNK> or miss sarcastic context. EL Klam 3la eh turns noisy comments like 'الخدمة بطيئة awi ومفيش signal' into structured word-level language IDs, normalized text, and sentiment for Telecom ticket triage, E-commerce delivery reviews, Fintech app feedback, and Brand Listening — cutting trainable encoder parameters by 49.7% in production via Model 3.",
  },
  {
    id: "datasets-provenance",
    source: "docs/DATASET_DECISION.md",
    section: "100% Real Human Corpora & Zero Cross-Split Leakage",
    keywords: [
      "dataset", "datasets", "data", "corpora", "corpus", "magedsaeed", "arabizi", "arsarcasm",
      "synthetic", "gpt", "human", "leakage", "overlap", "split", "train", "val", "test", "seed",
      "داتا", "بيانات", "تدريب", "تسريب", "حقيقيه", "ليكج",
    ],
    content:
      "All synthetic/GPT data was removed cleanly. LID combines MagedSaeed/arabic-english-code-switching-text (9,952 train / 1,244 val / 1,245 test) with real non-synthetic medievalo/arabizi-msa-transliteration (8,401 train / 510 val / 511 franco_test). Sentiment uses arbml/ArSarcasm_v2 (11,229 train / 1,248 val / 2,994 test across 5 dialects: Egypt, Gulf, Levant, Maghrebi, MSA). Dual-task 'both' has 254 rows (177 train / 38 val / 39 test). Seed is fixed at 42 and zero train/val/test leakage on normalized lowercased text is enforced by verify_zero_overlap().",
  },
  {
    id: "annotation-data-contract",
    source: "docs/ANNOTATION_GUIDELINES.md & DATA_CONTRACT.md",
    section: "Tagging Rules (AR / EN / OTHER_NE) & JSONL Data Contract",
    keywords: [
      "annotation", "guidelines", "tag", "tags", "ar", "en", "other_ne", "contract", "jsonl",
      "ignore", "schema", "tokens", "label", "dialect", "spot", "check", "vocab",
      "تاج", "تاجات", "قواعد", "وسم", "تصنيف",
    ],
    content:
      "Every word receives one LID tag: AR (Arabic script or Franco/Arabizi words like '3ayez', 'gamda', 'msh'), EN (English words like 'movie', 'signal', or normalized Arabized English like 'كومنت -> comment'), or OTHER_NE (punctuation, emojis, numbers, <URL>, <USER>, named entities). Padding and non-task positions use ignore_index=-100. Sentiment classes are Positive (0), Negative (1), Neutral (2). Vocabularies built strictly from training splits contain 25,953 words and 549 characters.",
  },
  {
    id: "normalization-m1",
    source: "src/data/normalizer.py",
    section: "M1 Multi-Script Normalization, b7b & UNK Reduction",
    keywords: [
      "normalize", "normalization", "normalizer", "m1", "franco", "arabizi", "b7b", "3ayez",
      "gamda", "unk", "oov", "lexicon", "transliteration", "negation", "punctuation", "emoji",
      "تطبيع", "فرانكو", "نورماليز", "ارقام", "تشكيل",
    ],
    content:
      "M1 normalizes Arabic script (removes tashkeel, unifies Alef variants and Alef Maqsura, keeps negation words and sentiment punctuation/emojis intact), maps Franco tokens using a 9,602-entry Arabizi lexicon plus digit rules (2->ء, 3->ع, 5->خ, 6->ط, 7->ح, 8->غ, 9->ق), and maps transliterated English words like 'كومنت' to 'comment'. For example, 'b7b' converts 7->ح to become 'بحب' and '3ayez' becomes 'عايز'. Both raw and normalized text fields are stored separately so Model 1 ablations can prove the exact UNK-rate reduction.",
  },
  {
    id: "model1-scratch",
    source: "docs/scratch_architecture.md",
    section: "Model 1: Custom PyTorch Transformer Built From Scratch",
    keywords: [
      "model1", "model 1", "scratch", "transformer", "pytorch", "attention", "scaled", "dot",
      "multihead", "decoder", "encoder", "causal", "mask", "no nn", "3.59m", "params", "0.9458",
      "سكراتش", "بناء", "ممنوع", "الاهتمام", "ماسكات",
    ],
    content:
      "Model 1 (3,587,331 parameters) implements TokenPositionEmbedding (sinusoidal positional encoding * sqrt(d_model)), ScaledDotProductAttention, MultiHeadAttention, PositionwiseFFN, EncoderStack, DecoderStack, padding masks, and causal look-ahead masks directly in pure PyTorch — strictly forbidding torch.nn.Transformer or nn.MultiheadAttention (verified by a static AST/regex test). Best 15-epoch word-only checkpoint reaches 0.9458 LID Test Macro-F1 and 0.7106 Franco Test F1, with train loss dropping 0.506->0.048 and validation loss 0.267->0.072 (no overfitting).",
  },
  {
    id: "model2-arabert-twitter",
    source: "src/train/train_hf.py & outputs/hf/tokenization_stats.csv",
    section: "Model 2: Separate Fine-Tuned AraBERTv02-Large-Twitter Pair & Subword Analysis",
    keywords: [
      "model2", "model 2", "separate", "arabert", "large", "twitter", "xlmr", "mbert", "subword",
      "word_ids", "pretrained", "tokenizer", "split", "0.9984", "0.6693", "0.7077", "epoch", "406", "compare", "accuracy", "parameters", "parameter",
      "موديل 2", "سبورورد", "توكنايزر", "منفصل",
    ],
    content:
      "Model 2 fine-tunes two independent aubmindlab/bert-large-arabertv02-twitter 24-layer encoders (406,233,094 trainable params combined with embeddings + bottom 8 layers frozen): one LID token classifier (LID Test Macro-F1 = 0.9984, Acc = 0.9992, Franco Acc = 0.9984, Both LID = 1.000) via word_ids(), and one Sentiment classifier using CLS+Mean concatenation pooling, smoothed class weights (p=0.15), label smoothing (0.05), cosine LR (1.8e-5), and hashtag/RT cleaning (Sentiment Test = 70.77% Acc / 0.6693 Macro-F1 / 0.7074 Weighted-F1; Val = 76.92% Acc / 0.7539 F1 — +13.4 F1 pts over TF-IDF 0.5351). Subword diagnostics show AraBERTv02-Large splits 23.16% of Arabic words (1.274 subwords/word) vs 58.55% (1.999) for mBERT.",
  },
  {
    id: "model3-multitask",
    source: "docs/multitask_design.md & outputs/multitask/",
    section: "Model 3: Shared-Encoder Multitask (+ Dialect Head), Gradient Isolation & Efficiency",
    keywords: [
      "model3", "model 3", "multitask", "shared", "encoder", "joint", "gradient", "isolation",
      "dialect", "auxiliary", "weighting", "lambda", "sampling", "overfit", "overfitting", "0.7024", "0.6681", "204", "50%", "best", "compare", "accuracy", "parameters", "parameter",
      "موديل 3", "مالتي", "مشترك", "اوفر", "اوفر فيت", "افضل", "احسن", "الفرق", "لهجه",
    ],
    content:
      "Model 3 shares a single aubmindlab/bert-large-arabertv02-twitter backbone (204,333,323 trainable params out of 371.2M total — 49.7% fewer trainable parameters than Model 2) with three task heads: LIDHead, CLS+Mean Sentiment MLP (class weight p=0.15, label smoothing 0.05), and an auxiliary 5-class DialectHead (msa, egypt, gulf, levant, magreb; lambda_dialect=0.35). Disjoint lid_train and sent_train batches enforce strict gradient isolation across LID and Sentiment+Dialect. Compared with Model 2, Multitask achieves 0.9978 LID Test Macro-F1 (99.89% Acc), 0.9984 Franco Acc, 1.000 Both LID F1, 70.24% Sentiment Test Accuracy (0.6681 Macro-F1, 0.7034 Weighted-F1), boosts Gulf dialect accuracy (0.6760 vs 0.6511, F1 0.6629 vs 0.6403), and peaks cleanly at epoch 2 via early stopping (best val Sent F1 = 0.7462, combined_score = 0.8724, 220.8 samples/s inference).",
  },
  {
    id: "ablations-charcnn",
    source: "outputs/ablations/ablation_table.csv & src/features/char_features.py",
    section: "Required 2x2 Ablation Study (WordCharCNN x Normalization) & 3-Seed Stability",
    keywords: [
      "ablation", "ablations", "2x2", "char", "cnn", "charcnn", "seed", "seeds", "stability",
      "other_ne", "class", "weight", "0.9918", "42", "123", "777",
      "تجارب", "مقارنه", "تأثير", "كاركتر",
    ],
    content:
      "Controlled 6-epoch 2x2 ablations on Model 1 prove character-level morphology drives code-switching robustness: Raw word-only baseline gets 0.9197 Test F1 (0.9238 with Normalization), whereas adding 1D WordCharCNN features jumps Test Macro-F1 to 0.9918 (Raw+CNN) and 0.9907 (Full Norm+CNN). Class-weighting OTHER_NE [1.0, 1.0, 2.5] achieves 0.9964 OTHER_NE F1. Repeating across 3 random seeds (42, 123, 777) yields low variance: 0.9232 ± 0.0013 on lid_test and 0.6642 ± 0.0005 on franco_test.",
  },
  {
    id: "evaluation-sentiment-shift",
    source: "README.md & outputs/analysis/",
    section: "Error Analysis, Val vs Test Sentiment Shift & Curated CS Benchmark",
    keywords: [
      "evaluation", "error", "analysis", "confusion", "matrix", "sentiment", "shift", "neutral",
      "negative", "val", "test", "0.7539", "0.6693", "0.7077", "both_test", "sarcasm", "dialect", "tfidf",
      "اخطاء", "تحليل", "ماتريكس", "لهجه", "مصري", "اختلاف",
    ],
    content:
      "Sentiment validation Macro-F1 (0.7539 / 76.92% acc for M2, 0.7462 F1 for M3) exceeds official test (0.6693 F1 / 70.77% acc for M2, 0.6681 F1 / 70.24% acc for M3) due to domain shift in ArSarcasm_v2: train/val skew Neutral-heavy (45.8% Neutral, 36.8% Negative, 38.8% URL headlines) while official test shifts sharply Negative + sarcastic (55.9% Negative, 24.9% Neutral, 14.7% URL). Upgrading to 24-layer AraBERTv02-Large-Twitter + CLS+Mean pooling + smoothed class weights + label smoothing (+ Dialect Aux Head in M3) raised Sentiment Test Accuracy by +8.7 pts (70.77% vs TF-IDF 62.09%) and Macro-F1 by +13.4 pts (0.6693 vs 0.5351). On both_test LID, both Model 2 and Model 3 reach 1.000 F1.",
  },
  {
    id: "verification-repro",
    source: "tests/ & notebooks/ & README.md",
    section: "Notebooks, Automated 69 Pytest Suite & Reproducibility",
    keywords: [
      "notebook", "notebooks", "pytest", "test", "tests", "check", "reproduce", "command",
      "run", "integrity", "verification", "nb",
      "نوت بوك", "تيست", "تشغيل", "تأكيد",
    ],
    content:
      "Five executed Jupyter notebooks trace every stage from raw data to ablations: M1_Data_Engineering_Pipeline.ipynb, M2_Scratch_Transformer_LID.ipynb, M3_Pretrained_XLMR.ipynb, M4_Multitask.ipynb, and M5_Evaluation_Ablations.ipynb. All pipeline invariants (zero split leakage, normalizer negation/Franco rules, pure PyTorch AST constraint guarding against nn.Transformer, causal mask shape, DialectHead isolation, and API inference schemas) are verified continuously by 69 automated pytest unit and integration checks.",
  },
];

// Cross-lingual synonym & root expansion map so Arabic, Franco, and English questions retrieve accurately
const BILINGUAL_EXPANSION: Record<string, string[]> = {
  // Arabic -> English technical concepts
  موديل: ["model", "model1", "model2", "model3"],
  موديلات: ["model1", "model2", "model3"],
  نموذج: ["model", "transformer"],
  الفرق: ["comparison", "separate", "multitask", "versus"],
  احسن: ["best", "0.7077", "0.6693", "model3"],
  افضل: ["best", "0.7077", "0.6693", "model3"],
  فرانكو: ["franco", "arabizi", "normalizer", "b7b", "3ayez"],
  تطبيع: ["normalization", "normalizer", "m1", "lexicon"],
  اوفر: ["overfit", "overfitting", "early", "stopping"],
  تضخم: ["overfit", "overfitting"],
  بيانات: ["dataset", "datasets", "corpora", "leakage"],
  داتا: ["dataset", "datasets", "corpora", "leakage"],
  تسريب: ["leakage", "overlap", "seed"],
  ازاي: ["how", "use", "usage", "upload", "setup"],
  استخدم: ["use", "usage", "live", "studio"],
  ارفع: ["upload", "batch", "csv"],
  ملف: ["file", "csv", "txt", "batch"],
  سيرفر: ["server", "api", "pytorch", "port"],
  اخبار: ["sentiment", "sarcasm", "dialect"],
  مشاعر: ["sentiment", "positive", "negative", "neutral"],
  اخطاء: ["error", "analysis", "confusion", "shift"],
  مصري: ["egyptian", "egypt", "dialect", "0.6557"],
  ممنوع: ["scratch", "nn", "pytorch", "mask"],
  تقييم: ["evaluation", "f1", "ablation", "matrix"],
  // Common Franco / shorthand expansions
  b7b: ["b7b", "normalization", "arabizi", "normalizer"],
  "3ayez": ["3ayez", "normalization", "arabizi", "lexicon"],
  xlmr: ["xlm-roberta", "xlmr", "model2", "model3"],
  "nn.transformer": ["scratch", "no", "nn", "transformer", "pytorch"],
};

const STOP_WORDS = new Set([
  "the", "is", "in", "on", "of", "to", "a", "an", "and", "or", "for", "with", "that", "this",
  "are", "was", "does", "do", "what", "which", "why", "who", "when", "where", "i", "we", "you",
  "هل", "ما", "هو", "هي", "في", "من", "على", "عن", "ايه", "لي", "ده", "دي", "و", "او", "مع",
]);

function normalizeText(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/[أإآ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه");
}

function tokenizeBilingual(raw: string): string[] {
  return normalizeText(raw)
    .replace(/[؟،؛]/g, " ")
    .replace(/[^\w\u0600-\u06FF\s.-]/g, " ")
    .split(/\s+/)
    .map((t) => t.replace(/^[.-]+|[.-]+$/g, ""))
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
}

function expandTokens(tokens: string[]): string[] {
  const out = new Set<string>(tokens);
  for (const tok of tokens) {
    const exp = BILINGUAL_EXPANSION[tok];
    if (exp) exp.forEach((e) => out.add(e));
    // Match Arabic words prefixed with "ال" / "و" / "ب"
    const cleanAr = tok.replace(/^(ال|و|ب|ل)/, "");
    if (cleanAr.length >= 2) {
      out.add(cleanAr);
      const expClean = BILINGUAL_EXPANSION[cleanAr];
      if (expClean) expClean.forEach((e) => out.add(e));
    }
  }
  return Array.from(out);
}

// Precompute tokenized documents & corpus IDF for true BM25 ranking
const DOC_TOKENS = KNOWLEDGE_BASE.map((c) => {
  const body = tokenizeBilingual(`${c.section} ${c.content} ${c.keywords.join(" ")}`);
  const freqs = new Map<string, number>();
  for (const tok of body) freqs.set(tok, (freqs.get(tok) ?? 0) + 1);
  return { chunk: c, length: body.length, freqs };
});

const AVG_DOC_LEN = DOC_TOKENS.reduce((acc, d) => acc + d.length, 0) / Math.max(1, DOC_TOKENS.length);
const N_DOCS = DOC_TOKENS.length;

function idf(term: string): number {
  let df = 0;
  for (const d of DOC_TOKENS) if (d.freqs.has(term)) df++;
  return Math.log(1 + (N_DOCS - df + 0.5) / (df + 0.5));
}

export function retrieveDocs(query: string, topK = 3): {
  queryTokens: string[];
  expandedTokens: string[];
  hits: Array<{ chunk: DocChunk; rawScore: number; relevance: number; matchedTerms: string[] }>;
} {
  const queryTokens = tokenizeBilingual(query);
  const expandedTokens = expandTokens(queryTokens);

  const k1 = 1.5;
  const b = 0.75;

  const ranked = DOC_TOKENS.map(({ chunk, length, freqs }) => {
    let bm25 = 0;
    const matched = new Set<string>();
    const kwSet = new Set(chunk.keywords.map((k) => normalizeText(k)));

    for (const term of expandedTokens) {
      const tf = freqs.get(term) ?? 0;
      const isDirectKw = kwSet.has(term);
      if (tf > 0 || isDirectKw) {
        matched.add(term);
        const weight = idf(term);
        const tfNorm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (length / AVG_DOC_LEN)));
        const exactBoost = queryTokens.includes(term) ? 1.25 : 0.85;
        const kwBoost = isDirectKw ? 0.65 : 0;
        bm25 += (weight * tfNorm + kwBoost) * exactBoost;
      }
    }

    return { chunk, rawScore: bm25, matchedTerms: Array.from(matched).slice(0, 6) };
  });

  ranked.sort((a, b) => b.rawScore - a.rawScore);
  const topRaw = Math.max(1e-6, ranked[0]?.rawScore ?? 0);

  // Calibrate relevance smoothly into 0..1 using saturation curve + relative rank
  const hits = ranked
    .filter((r) => r.rawScore > 0)
    .slice(0, topK)
    .map((r, idx) => {
      const sat = r.rawScore / (r.rawScore + 3.2);
      const rel = idx === 0 ? sat : Math.min(sat, (r.rawScore / topRaw) * 0.96);
      return {
        chunk: r.chunk,
        rawScore: Number(r.rawScore.toFixed(2)),
        relevance: Number(Math.max(0.05, Math.min(0.99, rel)).toFixed(2)),
        matchedTerms: r.matchedTerms,
      };
    });

  return { queryTokens, expandedTokens, hits };
}

function pickTopSentences(text: string, terms: string[], maxSentences = 2): string {
  const sentences = text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (sentences.length <= maxSentences) return sentences.join(" ");

  const scored = sentences.map((s, idx) => {
    const low = normalizeText(s);
    let hits = 0;
    for (const t of terms) if (low.includes(t)) hits++;
    return { s, idx, hits };
  });
  scored.sort((a, b) => b.hits - a.hits || a.idx - b.idx);
  return scored
    .slice(0, maxSentences)
    .sort((a, b) => a.idx - b.idx)
    .map((x) => x.s)
    .join(" ");
}

export function answerGroundedQuestion(query: string, topK = 4): RagResult {
  const isGreeting = /^(hi|hello|hey|salam|اهلا|السلام|ازيك|مرحبا|صباح|مساء|who are you|انت مين|ساعدني|help)[!?.؟\s]*$/i.test(query.trim());
  const effectiveQuery = isGreeting ? "EL Klam 3la eh project overview features live studio" : query;
  const { queryTokens, expandedTokens, hits } = retrieveDocs(effectiveQuery, topK);
  const topRaw = hits[0]?.rawScore ?? 0;
  const isArabicQuery = /[\u0600-\u06FF]/.test(query);

  // Strict anti-hallucination guardrail if no indexed project docs meaningfully match
  if (!isGreeting && (hits.length === 0 || topRaw < 1.35)) {
    const refusal = isArabicQuery
      ? "لم أجد إجابة موثقة لهذا السؤال داخل وثائق مشروع EL Klam 3la eh. جرب تسأل عن التطبيق، رفع ملفات CSV، تطبيع الفرانكو (M1)، معمارية الموديلات 1–3، الـ Dialect Head، أو نتائج التقييم."
      : "Not found in the EL Klam 3la eh project documentation. I strictly answer only from verified repo docs — ask about Live Studio usage, .csv batch uploads, PyTorch API connection, M1 normalization, Models 1–3, ablations, or evaluation benchmarks.";
    return {
      query,
      grounded: false,
      grounded_answer: refusal,
      retrieval_trace: {
        algorithm: "BM25 (k1=1.5, b=0.75) + Bilingual AR/EN Expansion + Refusal Guardrail",
        corpus_chunks: KNOWLEDGE_BASE.length,
        query_tokens: queryTokens,
        expanded_tokens: expandedTokens,
        top_confidence: 0,
      },
      sources: [],
    };
  }

  // Build concise strictly extractive grounded answer citing exact [1], [2] passages (used directly or as fallback when LLM key isn't set)
  const primarySummary = pickTopSentences(hits[0].chunk.content, expandedTokens, 2);
  const secondarySummary = hits[1] && hits[1].relevance >= 0.45 ? pickTopSentences(hits[1].chunk.content, expandedTokens, 1) : "";

  const answerParts = [
    `Based on verified project documentation: ${primarySummary} [1]`,
  ];
  if (secondarySummary) {
    answerParts.push(`${secondarySummary} [2]`);
  }

  return {
    query,
    grounded: true,
    grounded_answer: answerParts.join(" "),
    retrieval_trace: {
      algorithm: "BM25 (k1=1.5, b=0.75) + Bilingual AR/EN Expansion + Grounding Guardrail",
      corpus_chunks: KNOWLEDGE_BASE.length,
      query_tokens: queryTokens,
      expanded_tokens: expandedTokens,
      top_confidence: hits[0].relevance,
    },
    sources: hits.map((h) => ({
      id: h.chunk.id,
      source: h.chunk.source,
      section: h.chunk.section,
      relevance: h.relevance,
      raw_bm25: h.rawScore,
      matched_terms: h.matchedTerms,
      excerpt: h.chunk.content,
    })),
  };
}

export function getKnowledgeCorpusCount(): number {
  return KNOWLEDGE_BASE.length;
}
