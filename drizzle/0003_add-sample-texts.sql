CREATE TYPE "public"."sample_level" AS ENUM('easy', 'medium', 'hard');--> statement-breakpoint
CREATE TABLE "sample_texts" (
	"id" text PRIMARY KEY NOT NULL,
	"title" varchar(120),
	"content" text NOT NULL,
	"level" "sample_level" DEFAULT 'easy' NOT NULL,
	"sortOrder" integer DEFAULT 0 NOT NULL,
	"enabled" boolean DEFAULT true NOT NULL,
	"createdAt" timestamp DEFAULT now() NOT NULL
);
