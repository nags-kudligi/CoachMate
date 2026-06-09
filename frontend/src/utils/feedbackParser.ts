import type { ChatResponse } from '../types';

export type StarScores = Record<string, { score?: number; feedback?: string }>;

export interface ParsedEvaluation {
  overallScore: number;
  markdown: string;
  strengths: string[];
  improvements: string[];
  starScores?: StarScores;
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.map((x) => String(x).trim()).filter(Boolean);
}

export function parseOverallScore(res: ChatResponse): number {
  const m = res.metadata?.overall_score;
  if (m !== undefined && m !== null) return Number(m);
  const line = res.response?.match(/##\s*([\d.]+)\s*\/\s*10/i) ?? res.response?.match(/Overall Score:\s*([\d.]+)/i);
  return line ? parseFloat(line[1]) : 0;
}

export function parseStrengths(res: ChatResponse): string[] {
  const meta = res.metadata?.strengths;
  if (Array.isArray(meta) && meta.length > 0) return asStringArray(meta);

  const section = res.response?.match(/### What went well\s*([\s\S]*?)(?=###|$)/i);
  if (section) {
    return section[1]
      .split('\n')
      .map((l) => l.replace(/^[-*]\s*/, '').trim())
      .filter((l) => l.length > 2 && !l.startsWith('_'));
  }

  const legacy = res.response?.match(/Strengths:\s*([^\n]+)/i);
  if (legacy) {
    return legacy[1]
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return [];
}

export function parseImprovements(res: ChatResponse): string[] {
  const meta = res.metadata?.improvement_suggestions ?? res.metadata?.improvement_areas;
  if (Array.isArray(meta) && meta.length > 0) return asStringArray(meta);

  const section = res.response?.match(/### Focus next time\s*([\s\S]*?)(?=###|$)/i);
  if (section) {
    return section[1]
      .split('\n')
      .map((l) => l.replace(/^[-*]\s*/, '').trim())
      .filter((l) => l.length > 2 && !l.startsWith('_'));
  }

  const legacy = res.response?.match(/Areas to improve:\s*([^\n]+)/i);
  if (legacy) {
    return legacy[1]
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return [];
}

export function parseEvaluationResponse(res: ChatResponse): ParsedEvaluation {
  const starScores = res.metadata?.star_scores as StarScores | undefined;
  return {
    overallScore: parseOverallScore(res),
    markdown: (res.response || '').trim(),
    strengths: parseStrengths(res),
    improvements: parseImprovements(res),
    starScores,
  };
}

export function buildConsolidatedMarkdown(
  strengths: string[],
  improvements: string[],
  company: string
): string {
  const bullet = (items: string[]) =>
    items.length > 0
      ? items.map((s) => `- ${s}`).join('\n')
      : '- _None noted._';

  return [
    `### What went well`,
    '',
    bullet(strengths),
    '',
    `### Focus next time`,
    '',
    bullet(improvements),
    '',
    `### Tip for **${company}**`,
    '',
    improvements.length > 0
      ? `Prioritize **${improvements[0]}** across your stories before the next practice round.`
      : `Keep tying each story to **${company}** leadership principles and measurable outcomes.`,
  ].join('\n');
}

export function mergeUniquePoints(lists: string[][]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of lists) {
    for (const p of list) {
      const k = p.toLowerCase().replace(/\s+/g, ' ').trim();
      if (k.length < 3) continue;
      if (!seen.has(k)) {
        seen.add(k);
        out.push(p.trim());
      }
    }
  }
  return out;
}
