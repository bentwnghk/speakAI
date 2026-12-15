DROP INDEX "assessments_user_idx";--> statement-breakpoint
CREATE INDEX "assessments_user_created_idx" ON "assessments" USING btree ("userId","createdAt");--> statement-breakpoint
CREATE INDEX "generation_user_created_idx" ON "generation" USING btree ("userId","createdAt");