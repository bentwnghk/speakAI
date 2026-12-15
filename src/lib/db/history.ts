import { and, count, desc, eq, gt, isNull, or, sql } from "drizzle-orm";
import { db } from "@/lib/db";
import { assessments, generations } from "@/lib/db/schema";
import type {
  AssessmentListItem,
  GenerationListItem,
  HistoryPage,
} from "@/types/history";

/**
 * Default page size for history lists. The /history server component uses it
 * to preload the first page; client components keep it in sync via state.
 */
export const HISTORY_PAGE_SIZE = 10;

function clampPage(value: number): number {
  return Math.max(1, value);
}

function clampLimit(value: number): number {
  return Math.min(100, Math.max(1, value));
}

/**
 * Slim, paginated generation list for a user (non-expired rows only).
 *
 * Deliberately excludes `transcript` and `segments`: they are the heaviest
 * columns (full source text + per-word karaoke timings) and are only needed
 * by the detail view, which loads a single row via /api/generations/[id].
 */
export async function listGenerationsPage(
  userId: string,
  page: number,
  limit: number
): Promise<HistoryPage<GenerationListItem>> {
  const whereClause = and(
    eq(generations.userId, userId),
    or(
      isNull(generations.expiresAt),
      gt(generations.expiresAt, new Date())
    )
  );

  const [rows, totalResult] = await Promise.all([
    db
      .select({
        id: generations.id,
        title: generations.title,
        voice: generations.voice,
        speed: generations.speed,
        ttsCost: generations.ttsCost,
        createdAt: generations.createdAt,
        expiresAt: generations.expiresAt,
      })
      .from(generations)
      .where(whereClause)
      .orderBy(desc(generations.createdAt))
      .limit(clampLimit(limit))
      .offset((clampPage(page) - 1) * clampLimit(limit)),
    db.select({ count: count() }).from(generations).where(whereClause),
  ]);

  return {
    items: rows.map((g) => ({
      id: g.id,
      title: g.title,
      voice: g.voice,
      speed: g.speed,
      audioUrl: `/api/audio/${g.id}`,
      ttsCost: g.ttsCost,
      createdAt: g.createdAt.toISOString(),
      expiresAt: g.expiresAt ? g.expiresAt.toISOString() : null,
    })),
    total: totalResult[0]?.count ?? 0,
  };
}

/**
 * Slim, paginated assessment list for a user (non-expired rows only).
 *
 * Deliberately excludes `recognizedText`, per-dimension scores and the `words`
 * JSONB (full per-word/per-phoneme detail) — the detail view loads a single
 * row via /api/assessment/[id].
 */
export async function listAssessmentsPage(
  userId: string,
  page: number,
  limit: number
): Promise<HistoryPage<AssessmentListItem>> {
  const whereClause = and(
    eq(assessments.userId, userId),
    or(
      isNull(assessments.expiresAt),
      gt(assessments.expiresAt, new Date())
    )
  );

  const [rows, countResult] = await Promise.all([
    db
      .select({
        id: assessments.id,
        referenceText: assessments.referenceText,
        durationMs: assessments.durationMs,
        pronScore: assessments.pronScore,
        cost: assessments.cost,
        hasAudio: sql<boolean>`${assessments.audioPath} IS NOT NULL`,
        expiresAt: assessments.expiresAt,
        createdAt: assessments.createdAt,
      })
      .from(assessments)
      .where(whereClause)
      .orderBy(desc(assessments.createdAt))
      .limit(clampLimit(limit))
      .offset((clampPage(page) - 1) * clampLimit(limit)),
    db
      .select({ count: sql<number>`count(*)::int` })
      .from(assessments)
      .where(whereClause),
  ]);

  return {
    items: rows.map((a) => ({
      id: a.id,
      referenceText: a.referenceText,
      durationMs: a.durationMs,
      pronScore: a.pronScore,
      cost: a.cost,
      hasAudio: a.hasAudio,
      expiresAt: a.expiresAt ? a.expiresAt.toISOString() : null,
      createdAt: a.createdAt.toISOString(),
    })),
    total: countResult[0]?.count ?? 0,
  };
}
