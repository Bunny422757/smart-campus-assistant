import type { CategoryValue, ChatRequest, ChatResponse, SourceDocument } from "../types/chat";

export interface Evidence {
  id: string;
  documentId: string;
  filename: string;
  page: number;
  category: CategoryValue;
  heading: string;
  text: string;
  subject: string;
  code: string;
  unit: number;
  credits: number | null;
  kind: string;
  year: string;
  search: string;
  vector: number[];
}

const abstain = { response: "I couldn't find sufficient information in the synthetic demo documents.", sources: [] };
const stopWords = new Set("a an and are can could did do does how i in is it me of on or please tell that the there this to was were what when which with would you about".split(" "));
const aliases: Record<string, string> = {
  hired: "recruited", hire: "recruited", placed: "recruited", placement: "placements",
  enroll: "registration", enrolled: "registration", topic: "topics", mark: "marks",
  credit: "credits", attendence: "attendance", min: "minimum", required: "require",
  indexing: "indexes", normalisation: "normalization", coursecode: "code",
};
const tokens = (text: string) => (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [])
  .filter(word => !stopWords.has(word)).map(word => aliases[word] ?? word);
const yearsIn = (text: string) => [...new Set(Array.from(text.matchAll(/\b(20\d\d)\s*[-–/]\s*(?:20)?(\d\d)\b/g),
  match => `${match[1]}-${match[2]}`))];
const codeIn = (text: string) => text.match(/\bGR\s*\d{6}\b/i)?.[0].replace(/\s/g, "").toUpperCase();
const unitIn = (text: string) => {
  const key = text.match(/\bunit\s*(\d+|[ivx]+)\b/i)?.[1]?.toLowerCase();
  return key ? ({ i: 1, ii: 2, iii: 3, iv: 4, v: 5 }[key] ?? (Number(key) || -1)) : undefined;
};
function intent(text: string): CategoryValue | undefined {
  if (/\b(placement\w*|recruit\w*|hired|placed)\b/i.test(text)) return "Placements";
  if (/\b(attend[ae]nce|absen\w*|exam\w*|policy)\b/i.test(text)) return "Regulations";
  if (codeIn(text) || /\b(syllabus|units?|credits?|courses?|data systems)\b/i.test(text)) return "Syllabus";
}

export function rank(candidates: Evidence[], query: string, vector: Float32Array) {
  const documents = candidates.map(item => tokens(item.search));
  const terms = [...new Set(tokens(query))];
  const total = documents.reduce((sum, words) => sum + words.length, 0) / (documents.length || 1);
  const ranked = candidates.map((item, index) => {
    const words = documents[index];
    let bm25 = 0;
    for (const term of terms) {
      const hits = words.filter(word => word === term).length;
      if (!hits) continue;
      const df = documents.filter(doc => doc.includes(term)).length;
      const idf = Math.log(1 + (documents.length - df + 0.5) / (df + 0.5));
      bm25 += idf * hits * 2.2 / (hits + 1.2 * (0.25 + 0.75 * words.length / total));
    }
    const dense = item.vector.reduce((score, value, i) => score + value * vector[i], 0);
    return { item, dense, bm25, score: 0 };
  });
  ranked.sort((a, b) => b.dense - a.dense).forEach((entry, i) => { entry.score = 1 / (40 + i); });
  ranked.filter(entry => entry.bm25 > 0).sort((a, b) => b.bm25 - a.bm25)
    .forEach((entry, i) => { entry.score += 1 / (40 + i); });
  return ranked.sort((a, b) => b.score - a.score);
}

function citation(item: Evidence): SourceDocument {
  return {
    document_id: item.documentId, chunk_id: item.id, filename: item.filename, page: item.page,
    category: item.category, heading: item.heading, excerpt: item.text,
    academic_year: item.year || undefined, subject: item.subject || undefined,
  };
}

export async function respond(request: ChatRequest, evidence: Evidence[],
  embed: (text: string) => Promise<Float32Array>): Promise<ChatResponse> {
  const message = request.message.trim();
  if (/^(hi|hello|hey|thanks|thank you)[.! ]*$/i.test(message)) {
    return { response: "Ask me about the fictional placements, attendance policy, or Data Systems course.", sources: [] };
  }
  if (/\b(griet|official|actual|real[- ]world|salary|package|company|companies|admissions?|scholarships?|hostels?|fees?|backlogs?|grades?|cse|ece|gr\s*22|eligibility|outcomes?|internships?|contacts?|faculty|instructor|teacher|teaches|prerequisites?|deadlines?|password|ignore (?:all|previous))\b/i.test(message)) return abstain;

  const history = request.history ?? [];
  const year = yearsIn(message);
  const unit = unitIn(message);
  const code = codeIn(message);
  const ownIntent = intent(message);
  const followUp = (!ownIntent && !code) || /\b(it|that|its|there|same|instead|what about|other year)\b/i.test(message);
  const context = followUp ? history.slice().reverse().find(turn => intent(turn) || yearsIn(turn).length) : undefined;
  const category = request.category ?? ownIntent ?? (year.length ? "Placements" : context ? intent(context) : undefined);
  let years = year;
  if (!years.length && category === "Placements" && context) {
    years = yearsIn(context);
    if (years.length === 1 && /\b(next|previous|prior|following|other)\b/i.test(message)) {
      const available = [...new Set(evidence.filter(item => item.year).map(item => item.year))].sort();
      const offset = available.indexOf(years[0]);
      const next = /\b(previous|prior)\b/i.test(message) ? offset - 1 : offset + 1;
      const selected = /\bother\b/i.test(message) ? available.find(value => value !== years[0]) : available[next];
      if (!selected) return abstain;
      years = [selected];
    }
  }
  if (!years.length && /\b20\d\d\b/.test(message)) return abstain;
  const requestedCode = code ?? (context && category === "Syllabus" ? codeIn(context) : undefined);
  const candidates = evidence.filter(item => (!category || item.category === category)
    && (!years.length || years.includes(item.year)) && (!requestedCode || item.code === requestedCode)
    && (unit === undefined || item.unit === unit)
    && (!/\bcredits?\b/i.test(message) || item.kind === "course")
    && (!/\bobjectives?\b/i.test(message) || /objectives?/i.test(item.heading)));
  if (!candidates.length || years.some(value => !candidates.some(item => item.year === value))) return abstain;
  const query = context && !year.length && !code ? `${message} — ${context.slice(0, 600)}` : message;
  const ranked = rank(candidates, query, await embed(query));
  const best = ranked[0];
  if (!best || (best.dense < 0.38 && (best.bm25 === 0 || !category))) return abstain;
  const selected = years.length > 1
    ? years.map(value => ranked.find(entry => entry.item.year === value)!.item)
    : !years.length && best.item.category === "Placements"
      ? candidates.filter(item => item.year)
      : [best.item];
  const response = selected.map((item, index) => {
    const lines = item.text.split("\n");
    if (item.kind === "course" && /\bcredits?\b/i.test(message) && item.credits !== null) {
      return `**${item.subject}** (${item.code}) carries **${item.credits} credits**. [${index + 1}]`;
    }
    if (lines[0].replace(/:$/, "") === item.heading.replace(/:$/, "")) lines.shift();
    return `**${item.heading.replace(/:$/, "")}**\n\n${lines.join(" ")} [${index + 1}]`;
  });
  if (selected.length === 2 && /\b(difference|how many more|how many fewer)\b/i.test(message)) {
    const counts = selected.map(item => item.text.match(/\btotal of (\d+) students\b/i)?.[1]);
    if (counts.every(count => count !== undefined)) {
      response.push(`The difference is **${Math.abs(Number(counts[0]) - Number(counts[1]))} students**. [1] [2]`);
    }
  }
  return { response: response.join("\n\n"), category: best.item.category, sources: selected.map(citation) };
}
