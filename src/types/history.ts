import type { Segment } from "@/types/karaoke";

/**
 * Slim generation row for history lists.
 * Heavy fields (transcript, segments) are omitted — the detail view fetches
 * them on demand via /api/generations/[id].
 */
export interface GenerationListItem {
  id: string;
  title: string;
  voice: string;
  speed: number;
  audioUrl: string;
  ttsCost: string | null;
  createdAt: string;
  expiresAt: string | null;
}

/** Full generation record for the detail view (list item + heavy fields). */
export interface GenerationDetail extends GenerationListItem {
  transcript: string;
  segments?: Segment[];
}

/**
 * Slim assessment row for history lists.
 * Heavy fields (recognizedText, per-dimension scores, words) are omitted —
 * the detail view fetches them on demand via /api/assessment/[id].
 */
export interface AssessmentListItem {
  id: string;
  referenceText: string;
  durationMs: number;
  pronScore: number;
  cost: number;
  hasAudio: boolean;
  expiresAt: string | null;
  createdAt: string;
}

/** First-page payload used to hydrate the history tabs without a client fetch. */
export interface HistoryPage<T> {
  items: T[];
  total: number;
}
