"use client";

import { useSearchParams } from "next/navigation";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { HistoryList } from "@/components/history-list";
import { AssessmentHistory } from "@/components/assessment/assessment-history";
import { useUserSettings } from "@/hooks/use-settings";
import type {
  AssessmentListItem,
  GenerationListItem,
  HistoryPage,
} from "@/types/history";

interface HistoryTabsProps {
  /** First page preloaded by the server component — skips the initial client fetch. */
  initialAudio?: HistoryPage<GenerationListItem>;
  initialAssessments?: HistoryPage<AssessmentListItem>;
}

export function HistoryTabs({
  initialAudio,
  initialAssessments,
}: HistoryTabsProps) {
  const { t } = useUserSettings();
  const searchParams = useSearchParams();
  const defaultTab = searchParams.get("tab") === "assessment" ? "assessment" : "audio";

  return (
    <Tabs defaultValue={defaultTab}>
      <TabsList>
        <TabsTrigger value="audio">{t.history.tabAudio}</TabsTrigger>
        <TabsTrigger value="assessment">{t.history.tabAssessment}</TabsTrigger>
      </TabsList>

      {/* Both panels stay mounted (forceMount + hidden CSS) so switching tabs
          preserves list state and server-preloaded data instead of remounting
          with stale props. */}
      <TabsContent
        value="audio"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <HistoryList initialData={initialAudio} />
      </TabsContent>

      <TabsContent
        value="assessment"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <AssessmentHistory
          t={t.assessment}
          ht={t.history}
          initialData={initialAssessments}
        />
      </TabsContent>
    </Tabs>
  );
}
