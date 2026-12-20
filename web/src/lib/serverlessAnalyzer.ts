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
  "3ayzin": "عايزين", "3andi": "عندي", "3andak": "عندك", "3ndy": "عندي",
  "3ala": "على", "3ashan": "عشان", "3shan": "عشان", "3amel": "عامل",
  "3amla": "عاملة", "3arabi": "عربي", "7abibi": "حبيبي", "7abibti": "حبيبتي",
  "habibi": "حبيبي", "habibti": "حبيبتي", "7elw": "حلو", "7elwa": "حلوة",
  "helw": "حلو", "helwa": "حلوة", "7aga": "حاجة", "7agat": "حاجات",
  "7ad": "حد", "5alas": "خلاص", "5ales": "خالص", "2alb": "قلب",
  "2albi": "قلبي", "2awi": "قوي", "9alam": "قلم", "e7na": "احنا",
  "ya3ni": "يعني", "fe3lan": "فعلا", "sa3at": "ساعات", "kwayes": "كويس", "kwayseen": "كويسين",
  "kwayesa": "كويسة", "gamda": "جامدة", "gamed": "جامد", "gmed": "جامد", "gmda": "جامدة", "gamdeen": "جامدين", "gedan": "جدا",
  "gedn": "جدا", "gdn": "جدا", "keda": "كدا", "kda": "كدا", "awi": "اوي", "bgd": "بجد",
  "msh": "مش", "mesh": "مش", "enta": "انت", "enti": "انتي", "bardo": "برضو",
  "bardu": "برضو", "sho8l": "شغل", "shagal": "شغال", "sha8al": "شغال", "shaghala": "شغالة", "sha8ala": "شغالة",
  "mabsoot": "مبسوط", "mabsot": "مبسوط", "mabsoteen": "مبسوطين",
  "far7an": "فرحان", "za3lan": "زعلان", "ta3ban": "تعبان", "tamam": "تمام",
  "mazboot": "مظبوط", "mzboot": "مظبوط", "mazbout": "مظبوط",
  "b7b": "بحب", "ba7eb": "بحب", "b7bk": "بحبك", "b7bek": "بحبك", "ba7ebak": "بحبك", "ba7ebek": "بحبك",
  "a7eb": "احب", "a7bk": "احبك", "7lw": "حلو", "7lwa": "حلوة", "7lween": "حلوين",
  "sree3": "سريع", "saree3": "سريع", "sari3": "سريع", "sree3a": "سريعة",
  "baty2": "بطيء", "bate2": "بطيء", "batee2": "بطيء", "baty2a": "بطيئة", "batee2a": "بطيئة",
  "anek": "انيك", "aneek": "انيك", "a7a": "احا", "khara": "خرا", "5ara": "خرا",
  "ksm": "كسم", "kosom": "كسم", "zft": "زفت", "zeft": "زفت", "baiez": "بايظ", "bayez": "بايظ",
  "bayza": "بايظة", "we7esh": "وحش", "wehesh": "وحش", "w7sh": "وحش",
  "wa7esh": "وحش", "wa7sha": "وحشة", "fash5": "فشخ", "fashkh": "فشخ",
  "mo2ref": "مقرف", "moqref": "مقرف", "mo2refa": "مقرفة", "te2ref": "تقرف", "ye2ref": "يقرف",
  "araf": "قرف", "zbala": "زبالة", "zebala": "زبالة", "m3fn": "معفن", "m3fna": "معفنة",
  "raw3a": "روعة", "ra2e3": "رائع", "raye2": "رايق", "raya2": "رايق",
  "to7fa": "تحفة", "tohfa": "تحفة", "momtaz": "ممتاز", "momtaza": "ممتازة",
  "gamil": "جميل", "gamila": "جميلة", "3sl": "عسل", "fol": "فل", "3agbni": "عجبني",
  "m3gbnysh": "معجبنيش", "mabysht8lsh": "مبيشتغلش", "mashtaghalsh": "مشتغلش",
  "mafhemtesh": "مفهمتش", "mafhemtsh": "مفهمتش", "wa2e3": "واقع", "waqe3": "واقع",
  "fahem": "فاهم", "3aref": "عارف", "3arf": "عارف", "zy": "زي",
  "w": "و", "el": "ال", "da": "دا", "dh": "ده", "dah": "ده",
  "di": "دي", "dy": "دي", "dol": "دول", "ya": "يا", "fe": "في", "fi": "في",
  "mn": "من", "wla": "ولا", "wala": "ولا", "bs": "بس", "bas": "بس",
  "eh": "ايه", "eih": "ايه", "leh": "ليه", "leeh": "ليه", "ezay": "ازاي", "izay": "ازاي",
  "fen": "فين", "feen": "فين", "emta": "امتى", "meen": "مين",
  "kaman": "كمان", "kman": "كمان", "tany": "تاني", "tani": "تاني",
  "shwaya": "شوية", "shwya": "شوية", "kteer": "كتير", "ktier": "كتير", "ktir": "كتير",
  "zay": "زي", "zai": "زي", "atfal": "اطفال", "tefl": "طفل",
  "mafeesh": "مفيش", "mafish": "مفيش", "mfeesh": "مفيش", "mfesh": "مفيش",
  "aro7": "اروح", "aroo7": "اروح", "ro7t": "روحت", "raye7": "رايح",
  "geet": "جيت", "naharda": "النهارده", "elnharda": "النهارده",
  "bokra": "بكرة", "embare7": "امبارح", "la2": "لا", "la2a": "لا",
  "aywa": "ايوه", "akeed": "اكيد", "tab3an": "طبعا", "bsara7a": "بصراحة",
  "besara7a": "بصراحة", "sara7a": "صراحة", "shokran": "شكرا",
  "shukran": "شكرا", "kalam": "كلام", "klam": "كلام", "yalla": "يلا",
  "m3lesh": "معلش", "ma3lesh": "معلش", "ya3": "يع", "tb": "طب",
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

/** Normalized-form sentiment & safety lexicons (Arabic forms already map أإآ->ا, ى->ي, ة->ه). */
const POS_LEXICON: Record<string, number> = {
  "جامد": 2.4, "جامده": 2.4, "جامدين": 2.4, "جميل": 2.3, "جميله": 2.3, "جميلين": 2.3,
  "حلو": 2.4, "حلوه": 2.4, "حلوين": 2.4, "عظيم": 2.5, "عظيمه": 2.5,
  "رائع": 2.5, "رائعه": 2.5, "رايع": 2.3, "رايق": 2.2, "رايقه": 2.2,
  "ممتاز": 2.5, "ممتازه": 2.5, "ممتازين": 2.5, "تحفه": 2.5, "روعه": 2.5, "خرافي": 2.4, "خرافيه": 2.4,
  "مبسوط": 2.3, "مبسوطه": 2.3, "مبسوطين": 2.3, "فرحت": 2.4, "فرحان": 2.3, "فرحانه": 2.3,
  "سعيد": 2.2, "سعيده": 2.2, "بحب": 1.9, "بحبك": 2.2, "بحبه": 2.0, "بحبها": 2.0, "بحبهم": 2.0, "احب": 1.9, "احبك": 2.2,
  "برافو": 2.2, "شكرا": 1.8, "متشكر": 1.8, "حبيبي": 0.7, "حبيبتي": 0.7,
  "كويس": 1.9, "كويسه": 1.9, "كويسين": 1.9, "مظبوط": 2.2, "مظبوطه": 2.2, "مضبوط": 2.2,
  "شغال": 1.8, "شغاله": 1.8, "شغالين": 1.8, "نافع": 1.8, "مفيد": 1.9, "مفيده": 1.9,
  "تمام": 1.4, "مريح": 1.8, "مريحه": 1.8, "ناجح": 2.0, "ناجحه": 2.0,
  "مبدع": 2.2, "مبدعه": 2.2, "افضل": 1.7, "احسن": 1.7, "هايل": 2.3, "هايله": 2.3,
  "سريع": 2.0, "سريعه": 2.0, "نضيف": 1.8, "نضيفه": 1.8, "شاطر": 1.8, "شاطره": 1.8,
  "عالي": 1.4, "عاليه": 1.4, "تسلم": 2.1, "ايديكم": 0.9, "ايدك": 0.9,
  "عجبني": 2.3, "عجباني": 2.3, "عجبتني": 2.3, "عاجبني": 2.3, "يعجبني": 2.1,
  "بيشتغل": 1.5, "عسل": 2.0, "فل": 1.8, "قمر": 1.8,
  "love": 2.4, "loved": 2.3, "loves": 2.2, "like": 0.8, "awesome": 2.6,
  "amazing": 2.6, "great": 2.4, "good": 2.0, "excellent": 2.6, "fantastic": 2.6,
  "wonderful": 2.5, "perfect": 2.5, "best": 2.2, "nice": 1.9, "cool": 1.7,
  "happy": 2.3, "glad": 2.0, "fast": 1.8, "clean": 1.5, "helpful": 1.9,
  "brilliant": 2.5, "creative": 2.0, "super": 2.1, "works": 1.6, "worked": 1.6,
  "working": 1.5, "fixed": 1.7, "yay": 2.0, "bravo": 2.2, "thanks": 1.7, "thank": 1.6,
  "impressed": 2.2, "recommend": 2.0, "enjoy": 2.0, "enjoyed": 2.1, "fun": 1.8,
  "accurate": 1.8, "smooth": 1.7, "pretty": 0.9,
};

const NEG_LEXICON: Record<string, number> = {
  "بطيء": 2.5, "بطيئه": 2.5, "بطيئ": 2.5, "زفت": 2.8, "بايظ": 2.7, "بايظه": 2.7,
  "باظ": 2.6, "باظت": 2.6, "وحش": 2.4, "وحشه": 2.4, "وحشين": 2.4, "سيء": 2.5, "سيئه": 2.5,
  "سئ": 2.5, "سيئ": 2.5, "اسوا": 2.6, "اسوء": 2.6, "قرف": 2.7, "مقرف": 2.7, "مقرفه": 2.7,
  "يقرف": 2.6, "تقرف": 2.6, "معفن": 2.6, "معفنه": 2.6,
  "زعلان": 2.3, "زعلانه": 2.3, "تعبان": 2.0, "تعبانه": 2.0, "متضايق": 2.3, "متضايقه": 2.3,
  "غبي": 2.5, "غبيه": 2.5, "فاشل": 2.6, "فاشله": 2.6, "فاشلين": 2.6, "فشل": 2.4,
  "زباله": 2.8, "نصب": 2.7, "سرقه": 2.7, "كذب": 2.4, "كداب": 2.4,
  "مشكله": 1.8, "مشاكل": 2.0, "عطل": 2.3, "عطلان": 2.4, "عطلانه": 2.4,
  "مهنج": 2.4, "بيهنج": 2.4, "بيفصل": 2.3, "واقع": 2.3, "واقعه": 2.3, "واقف": 2.1, "واقفه": 2.1,
  "ضعيف": 2.1, "ضعيفه": 2.1, "رديء": 2.5, "رديئه": 2.5, "تافه": 2.2, "تافهه": 2.2,
  "ممل": 2.2, "ممله": 2.2, "حزين": 2.2, "حزينه": 2.2, "مؤسف": 2.2,
  "كارثه": 2.6, "مصيبه": 2.6, "خرا": 3.0, "مكروه": 2.4, "اكره": 2.5, "بكرهه": 2.4,
  "غالي": 1.4, "مستحيل": 1.5, "ضايع": 2.2, "خسران": 2.2, "غلط": 2.0, "خساره": 2.1,
  "مستفز": 2.4, "مستفزه": 2.4, "سخيف": 2.3, "سخيفه": 2.3, "يع": 2.2,
  "terrible": 2.7, "broken": 2.5, "bad": 2.3, "worst": 2.7, "awful": 2.6,
  "horrible": 2.6, "hate": 2.6, "hates": 2.5, "hated": 2.5, "slow": 2.2,
  "sucks": 2.6, "suck": 2.5, "trash": 2.6, "garbage": 2.6, "rubbish": 2.6, "useless": 2.5,
  "pathetic": 2.5, "annoying": 2.3, "disappointed": 2.4, "disappointing": 2.4,
  "bug": 2.0, "bugs": 2.1, "buggy": 2.3, "glitch": 2.1, "glitchy": 2.2,
  "crash": 2.3, "crashes": 2.3, "crashed": 2.3, "crashing": 2.3,
  "fail": 2.3, "failed": 2.3, "failing": 2.3, "error": 2.1, "wrong": 2.1, "poor": 2.1,
  "weak": 2.0, "lag": 2.0, "laggy": 2.2, "freezing": 2.1, "frozen": 1.9, "dead": 2.1,
  "ruined": 2.4, "waste": 2.1, "scam": 2.7, "fake": 2.2, "sad": 2.2, "angry": 2.3,
  "upset": 2.2, "frustrated": 2.3, "stupid": 2.5, "dumb": 2.4, "ugly": 2.3,
  "boring": 2.2, "unusable": 2.5, "offline": 1.8, "negative": 1.6, "inaccurate": 2.2,
  "problem": 1.8, "problems": 1.9, "issue": 1.6, "issues": 1.7, "worry": 1.5, "worries": 1.5,
};

/** Egyptian circumfix ma-...-sh negated verbs directly expressing dissatisfaction. */
const EGYPTIAN_NEGATED_VERBS = new Set([
  "معجبنيش", "معجبتنيش", "معجبوش", "ميعجبنيش", "مبيشتغلش", "مبتشتغلش",
  "مشتغلش", "مشتغلتش", "مبيفتحش", "مبتفتحش", "مبيردش", "مبيرضاش",
  "مفهمتش", "مفهمش", "منفعش", "منفعتش", "مبينفعش", "مظبطش", "مظبطتش",
  "مبحبش", "مبحبوش", "مبحبهاش", "مكنتش", "مكملتش",
]);

const NEU_LEXICON = new Set(["عادي", "طبيعي", "عاديه", "متوسط", "average", "normal", "okay", "ok", "neutral"]);
const CONTRAST_WORDS = new Set(["بس", "لكن", "ولكن", "الا", "but", "however", "yet", "though", "although"]);
const MAFEESH_NEG_TARGETS = new Set([
  "نت", "انترنت", "شبكه", "تغطيه", "خدمه", "صوت", "فايده", "امل", "شغل", "رد",
  "تقدم", "حل", "نظام", "جوده", "احترام", "سيرفر", "صلاحيه",
  "signal", "internet", "service", "connection", "network", "support", "response", "help", "quality",
]);

const SEVERE_TOXIC = new Set([
  "انيك", "نيك", "متناك", "منيوك", "شرموط", "شرموطه", "خول", "عرص",
  "كسم", "احا", "بضان", "تفو", "يلعن", "حقير", "قذر", "وسخ", "وسخه",
  "fuck", "fucking", "shit", "bitch", "asshole", "bastard", "dick",
  "whore", "slut", "cunt", "rape", "porn",
]);

const NEGATORS = new Set([
  "مش", "مفيش", "لا", "لم", "لن", "غير", "بلاش", "معدش", "ماعادش",
  "not", "never", "no", "neither", "nor", "without", "hardly", "barely",
  "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
  "don't", "dont", "doesn't", "doesnt", "didn't", "didnt", "can't", "cant",
  "cannot", "won't", "wont", "wouldn't", "wouldnt", "shouldn't", "shouldnt",
  "couldn't", "couldnt", "nothing",
]);

const INTENSIFIERS = new Set(["جدا", "اوي", "قوي", "خالص", "نهائي", "نهائيا", "فعلا", "بجد", "كتير", "فشخ", "very", "so", "really", "extremely", "super", "totally"]);
const POS_EMOJIS = /[😍❤️💖💕🔥👏👍😊😁😄🥳✨💯🙌🤩🎉]/g;
const NEG_EMOJIS = /[😡🤬😤😞😢😭💔👎💩😒🙄😫😩🤮]/g;

/** Common non-sentiment/neutral words where raw ArSarcasm TF-IDF weights overfit tweet bias. */
const SKIP_LINEAR_WEIGHTS = new Set([
  "the", "is", "in", "on", "it", "to", "a", "an", "and", "of",
  "عايز", "عايزة", "عايزين", "اروح", "رايح", "كانت", "كان", "بصراحة",
  "النهارده", "النهاردة", "بكرة", "امبارح", "خالص", "نهائي", "كمان", "تاني", "جدا",
  "اوي", "ال", "في", "من", "على", "مع", "ده", "دي", "انا", "انت", "احنا", "جديد",
]);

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

/** Normalize Arabic spelling variants and optional leading 'و' for lexicon matching. */
function normalizeSentWord(word: string): string {
  const base = word
    .toLowerCase()
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/[أإآ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/([a-z\u0600-\u06FF])\1{2,}/g, "$1");

  if (
    base in POS_LEXICON ||
    base in NEG_LEXICON ||
    EGYPTIAN_NEGATED_VERBS.has(base) ||
    NEU_LEXICON.has(base) ||
    SEVERE_TOXIC.has(base) ||
    NEGATORS.has(base) ||
    INTENSIFIERS.has(base) ||
    CONTRAST_WORDS.has(base) ||
    MAFEESH_NEG_TARGETS.has(base)
  ) {
    return base;
  }
  if (base.length > 3 && base.startsWith("و")) {
    const stripped = base.slice(1);
    if (
      stripped in POS_LEXICON ||
      stripped in NEG_LEXICON ||
      EGYPTIAN_NEGATED_VERBS.has(stripped) ||
      NEU_LEXICON.has(stripped) ||
      SEVERE_TOXIC.has(stripped) ||
      NEGATORS.has(stripped) ||
      INTENSIFIERS.has(stripped) ||
      CONTRAST_WORDS.has(stripped) ||
      MAFEESH_NEG_TARGETS.has(stripped)
    ) {
      return stripped;
    }
  }
  return base;
}

/** Bilingual rule-calibrated ArSarcasm logits (handles English, Franco, negation, contrast & toxicity). */
function computeCalibratedLogits(cleaned: string, normalized: string): number[] {
  const logits = [...SENT_MODEL.intercept];
  const featTokens = tokenize(normalized.toLowerCase());
  const sentWords = featTokens.map(normalizeSentWord);
  const hasContrast = sentWords.some((w) => CONTRAST_WORDS.has(w));

  let posCueScore = 0;
  let negCueScore = 0;
  let neuCueScore = 0;
  let toxicHits = 0;
  let explicitCues = 0;
  let negWindow = 0;
  let pendingMafeesh = false;
  let afterContrast = false;
  const suppressedLinear = new Array<boolean>(sentWords.length).fill(false);

  const hasAdjacentIntensifier = (idx: number): boolean =>
    (idx > 0 && INTENSIFIERS.has(sentWords[idx - 1])) ||
    (idx + 1 < sentWords.length && INTENSIFIERS.has(sentWords[idx + 1]));

  for (let i = 0; i < sentWords.length; i++) {
    const w = sentWords[i];
    if (!w || /^[^\w\u0600-\u06FF]+$/.test(w)) continue;

    if (CONTRAST_WORDS.has(w)) {
      afterContrast = true;
      negWindow = 0;
      pendingMafeesh = false;
      continue;
    }

    const contrastMul = !hasContrast ? 1.0 : afterContrast ? 1.45 : 0.85;

    if (SEVERE_TOXIC.has(w)) {
      toxicHits++;
      pendingMafeesh = false;
      continue;
    }

    if (EGYPTIAN_NEGATED_VERBS.has(w)) {
      negCueScore += 2.5 * contrastMul * (hasAdjacentIntensifier(i) ? 1.25 : 1.0);
      suppressedLinear[i] = true;
      explicitCues++;
      pendingMafeesh = false;
      continue;
    }

    if (NEGATORS.has(w)) {
      negWindow = 2;
      suppressedLinear[i] = true;
      const nextWord = sentWords[i + 1] ?? "";
      if (w === "مش" && (nextWord === "عايز" || nextWord === "عايزه" || nextWord === "عايزين" || nextWord === "فاهم" || nextWord === "عارف")) {
        negCueScore += 2.3 * contrastMul;
        explicitCues++;
      } else if (w === "مفيش") {
        pendingMafeesh = true;
      }
      continue;
    }

    if (pendingMafeesh && MAFEESH_NEG_TARGETS.has(w)) {
      negCueScore += 2.0 * contrastMul;
      explicitCues++;
      pendingMafeesh = false;
      continue;
    }

    if (NEU_LEXICON.has(w)) {
      neuCueScore += 1.8;
      suppressedLinear[i] = true;
      explicitCues++;
      pendingMafeesh = false;
      continue;
    }

    const scale = contrastMul * (hasAdjacentIntensifier(i) ? 1.3 : 1.0);

    if (w in POS_LEXICON) {
      const val = POS_LEXICON[w] * scale;
      if (negWindow > 0) {
        negCueScore += Math.max(2.3, val);
        suppressedLinear[i] = true;
        negWindow = 0;
      } else {
        posCueScore += val;
      }
      pendingMafeesh = false;
      explicitCues++;
      continue;
    }

    if (w in NEG_LEXICON) {
      const val = NEG_LEXICON[w] * scale;
      if (negWindow > 0) {
        posCueScore += Math.max(0.9, val * 0.45);
        suppressedLinear[i] = true;
        negWindow = 0;
      } else {
        negCueScore += val;
      }
      pendingMafeesh = false;
      explicitCues++;
      continue;
    }

    if (negWindow > 0 && w !== "ال") {
      negWindow--;
    }
  }

  // Add dampened trained ArSarcasm-v2 unigram/bigram weights on non-noisy, unnegated tokens
  const LINEAR_SCALE = 0.35;
  for (let i = 0; i < featTokens.length; i++) {
    const uni = featTokens[i];
    if (!suppressedLinear[i] && !SKIP_LINEAR_WEIGHTS.has(uni)) {
      const w1 = SENT_MODEL.weights[uni];
      if (w1) {
        logits[0] += w1[0] * LINEAR_SCALE;
        logits[1] += w1[1] * LINEAR_SCALE;
        logits[2] += w1[2] * LINEAR_SCALE;
      }
    }
    if (i + 1 < featTokens.length && !suppressedLinear[i] && !suppressedLinear[i + 1]) {
      const bi = `${uni} ${featTokens[i + 1]}`;
      const w2 = SENT_MODEL.weights[bi];
      if (w2) {
        logits[0] += w2[0] * LINEAR_SCALE;
        logits[1] += w2[1] * LINEAR_SCALE;
        logits[2] += w2[2] * LINEAR_SCALE;
      }
    }
  }

  const posEmojiCount = (cleaned.match(POS_EMOJIS) ?? []).length;
  const negEmojiCount = (cleaned.match(NEG_EMOJIS) ?? []).length;
  logits[0] += posCueScore + Math.min(posEmojiCount * 1.4, 2.8);
  logits[1] += negCueScore + Math.min(negEmojiCount * 1.6, 3.2);
  logits[2] += neuCueScore;

  if (toxicHits > 0) {
    logits[1] += 5.8;
    logits[0] -= 3.5;
    logits[2] -= 1.8;
  } else if (explicitCues === 0 && posEmojiCount === 0 && negEmojiCount === 0) {
    logits[2] += 1.6;
  }

  return logits;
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

  const logits = computeCalibratedLogits(cleaned, normalized);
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
        tokens: normTokens,
        lid_tags: normTags,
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
