import type { Metadata } from "next";
import { Suspense } from "react";
import { redirect } from "next/navigation";
import { auth } from "@/lib/auth";
import { Skeleton } from "@/components/ui/skeleton";
import { HistoryPageHeader } from "@/components/history-page-header";
import { HistoryTabs } from "@/components/history-tabs";
import {
  HISTORY_PAGE_SIZE,
  listAssessmentsPage,
  listGenerationsPage,
} from "@/lib/db/history";
import type {
  AssessmentListItem,
  GenerationListItem,
  HistoryPage,
} from "@/types/history";

export const metadata: Metadata = {
  title: "History - Mr.\u{1F196} SpeakAI",
};

function HistoryTabsSkeleton() {
  return (
    <div className="space-y-3">
      <Skeleton className="h-9 w-48 rounded-lg" />
      {Array.from({ length: 3 }).map((_, i) => (
        <Skeleton key={i} className="h-20 w-full rounded-lg" />
      ))}
    </div>
  );
}

/**
 * Loads the first page of both history lists on the server so the page
 * renders with data instead of a client-side fetch waterfall
 * (JS hydration -> session -> API). If the DB queries fail we fall back to
 * `undefined` and the client components fetch as before.
 */
async function HistoryTabsData() {
  const session = await auth();
  if (!session?.user?.id) {
    redirect("/login");
  }

  let initialAudio: HistoryPage<GenerationListItem> | undefined;
  let initialAssessments: HistoryPage<AssessmentListItem> | undefined;
  try {
    [initialAudio, initialAssessments] = await Promise.all([
      listGenerationsPage(session.user.id, 1, HISTORY_PAGE_SIZE),
      listAssessmentsPage(session.user.id, 1, HISTORY_PAGE_SIZE),
    ]);
  } catch (error) {
    console.error("Failed to preload history data:", error);
  }

  return (
    <HistoryTabs
      initialAudio={initialAudio}
      initialAssessments={initialAssessments}
    />
  );
}

export default function HistoryPage() {
  return (
    <div className="space-y-6">
      <HistoryPageHeader />
      <Suspense fallback={<HistoryTabsSkeleton />}>
        <HistoryTabsData />
      </Suspense>
    </div>
  );
}
