import type { PronunciationScores, WordResult } from "@/types/assessment";

const MISPRONUNCIATION_THRESHOLD = 60;

// Strip leading/trailing punctuation so "year," matches "year" and "'bun" matches "bun".
const normalizeWord = (w: string): string =>
  w.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "");

function normalizeReference(refText: string): string[] {
  return refText.split(/\s+/).map(normalizeWord).filter(Boolean);
}

/** Longest-common-subsequence pairing of reference and recognized word indexes. */
function alignWords(ref: string[], rec: string[]): [number, number][] {
  const n = ref.length;
  const m = rec.length;
  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] =
        ref[i] === rec[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const pairs: [number, number][] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (ref[i] === rec[j]) {
      pairs.push([i, j]);
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }
  return pairs;
}

/**
 * Client-side equivalent of the service's miscue detection, which is not
 * available in continuous recognition. Aligns recognized words to the reference
 * text in order (LCS) and tags the differences:
 * - gap with equal reference/recognized counts: substitution → Mispronunciation
 * - extra recognized words → Insertion
 * - reference words never spoken → Omission (inserted as placeholder words)
 * Returns the full word list in reference order.
 */
export function applyMiscue(recognizedWords: WordResult[], refText: string): WordResult[] {
  const ref = normalizeReference(refText);
  const rec = recognizedWords.map((w) => normalizeWord(w.Word));
  const pairs = alignWords(ref, rec);
  pairs.push([ref.length, rec.length]);

  const out: WordResult[] = [];
  let ri = 0;
  let ci = 0;

  const omission = (refIdx: number): WordResult => {
    const prev = out[out.length - 1];
    return {
      Word: ref[refIdx],
      Offset: prev ? prev.Offset + prev.Duration : 0,
      Duration: 0,
      PronunciationAssessment: { AccuracyScore: 0, ErrorType: "Omission" },
    };
  };

  for (const [pr, pc] of pairs) {
    const refGap = pr - ri;
    const recGap = pc - ci;

    if (refGap === recGap) {
      for (let k = 0; k < recGap; k++) {
        const w = recognizedWords[ci + k];
        if (w.PronunciationAssessment.ErrorType === "None") {
          w.PronunciationAssessment.ErrorType = "Mispronunciation";
        }
        out.push(w);
      }
    } else {
      for (let k = 0; k < refGap; k++) out.push(omission(ri + k));
      for (let k = 0; k < recGap; k++) {
        const w = recognizedWords[ci + k];
        w.PronunciationAssessment.ErrorType = "Insertion";
        out.push(w);
      }
    }

    if (pr < ref.length) {
      const w = recognizedWords[pc];
      if (
        w.PronunciationAssessment.AccuracyScore < MISPRONUNCIATION_THRESHOLD &&
        w.PronunciationAssessment.ErrorType === "None"
      ) {
        w.PronunciationAssessment.ErrorType = "Mispronunciation";
      }
      out.push(w);
    }
    ri = pr + 1;
    ci = pc + 1;
  }

  return out;
}

/**
 * Recomputes whole-text accuracy, completeness and pronunciation scores from the
 * aligned word list (same approach as Microsoft's continuous-mode sample):
 * accuracy = mean word accuracy excluding insertions, completeness = share of
 * correctly read words, pron score = weighted blend with the lowest dimension
 * weighted heaviest. Fluency and prosody keep their per-segment averages.
 */
export function rescoreFromWords(
  words: WordResult[],
  base: PronunciationScores,
  hasProsody: boolean
): PronunciationScores {
  const scored = words.filter((w) => w.PronunciationAssessment.ErrorType !== "Insertion");
  if (scored.length === 0) return base;

  const accuracy =
    scored.reduce((sum, w) => sum + w.PronunciationAssessment.AccuracyScore, 0) / scored.length;
  const correct = words.filter((w) => w.PronunciationAssessment.ErrorType === "None").length;
  const completeness = Math.min(100, (correct / scored.length) * 100);

  const dims = [accuracy, base.FluencyScore, completeness];
  if (hasProsody) dims.push(base.ProsodyScore);
  dims.sort((a, b) => a - b);
  const weights = hasProsody ? [0.4, 0.2, 0.2, 0.2] : [0.6, 0.2, 0.2];
  const pron = dims.reduce((sum, d, i) => sum + d * weights[i], 0);

  return {
    AccuracyScore: accuracy,
    FluencyScore: base.FluencyScore,
    CompletenessScore: completeness,
    ProsodyScore: base.ProsodyScore,
    PronScore: pron,
  };
}
