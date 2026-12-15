-- Admin-managed sample texts for the /assessment picker
DO $$ BEGIN
  CREATE TYPE sample_level AS ENUM ('easy', 'medium', 'hard');
EXCEPTION
  WHEN duplicate_object THEN null;
END $$;

CREATE TABLE IF NOT EXISTS "sample_texts" (
  "id" text PRIMARY KEY DEFAULT gen_random_uuid(),
  "title" varchar(120),
  "content" text NOT NULL,
  "level" sample_level NOT NULL DEFAULT 'easy',
  "sortOrder" integer NOT NULL DEFAULT 0,
  "enabled" boolean NOT NULL DEFAULT true,
  "createdAt" timestamp NOT NULL DEFAULT NOW()
);

-- Seed the five samples previously hardcoded in the i18n dictionaries.
-- Only inserts when the table is empty so re-running stays idempotent.
INSERT INTO "sample_texts" ("id", "title", "content", "level", "sortOrder", "enabled")
SELECT
  'a1e2c3d4-0001-4a5b-8c6d-000000000001',
  'Quick Brown Fox',
  'The quick brown fox jumps over the lazy dog.',
  'easy'::sample_level, 1, true
WHERE NOT EXISTS (SELECT 1 FROM "sample_texts")
UNION ALL
SELECT
  'a1e2c3d4-0002-4a5b-8c6d-000000000002',
  'A Wonderful Day',
  'The weather is wonderful today, perfect for a walk in the park.',
  'easy'::sample_level, 2, true
WHERE NOT EXISTS (SELECT 1 FROM "sample_texts")
UNION ALL
SELECT
  'a1e2c3d4-0003-4a5b-8c6d-000000000003',
  'Seashells',
  'She sells seashells by the seashore.',
  'medium'::sample_level, 3, true
WHERE NOT EXISTS (SELECT 1 FROM "sample_texts")
UNION ALL
SELECT
  'a1e2c3d4-0004-4a5b-8c6d-000000000004',
  'Woodchuck',
  'How much wood would a woodchuck chuck if a woodchuck could chuck wood?',
  'hard'::sample_level, 4, true
WHERE NOT EXISTS (SELECT 1 FROM "sample_texts")
UNION ALL
SELECT
  'a1e2c3d4-0005-4a5b-8c6d-000000000005',
  'Peter Piper',
  'Peter Piper picked a peck of pickled peppers.',
  'hard'::sample_level, 5, true
WHERE NOT EXISTS (SELECT 1 FROM "sample_texts");
