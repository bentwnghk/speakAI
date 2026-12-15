-- Composite indexes to speed up /history list queries:
-- both lists filter by userId, order by createdAt DESC, and paginate.
-- The assessments composite index replaces the old userId-only index.

DROP INDEX IF EXISTS assessments_user_idx;
CREATE INDEX IF NOT EXISTS "generation_user_created_idx" ON "generation"("userId", "createdAt");
CREATE INDEX IF NOT EXISTS "assessments_user_created_idx" ON "assessments"("userId", "createdAt");
