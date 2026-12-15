"use client";

import {
  useEffect,
  useState,
  useCallback,
  useRef,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
  Search,
  Loader2,
  Volume2,
  ShieldCheck,
  ShoppingCart,
  LogIn,
  ChevronLeft,
  ChevronRight,
  Mic,
  Clock,
  Coins,
  BookOpen,
  Plus,
  Pencil,
  Trash2,
  GripVertical,
} from "lucide-react";
import { toast } from "sonner";
import { useUserSettings } from "@/hooks/use-settings";
import { AudioPlayer } from "@/components/audio-player";
import { ScoreOverview } from "@/components/assessment/score-overview";
import { TranscriptView } from "@/components/assessment/transcript-view";
import { ErrorSummary } from "@/components/assessment/error-summary";
import { ReferenceAudioSection } from "@/components/assessment/reference-audio-section";
import { WordDetail } from "@/components/assessment/word-detail";
import { PhonemeAnalysis } from "@/components/assessment/phoneme-analysis";
import { FeedbackCard } from "@/components/assessment/feedback-card";
import { StressAnalysis } from "@/components/assessment/stress-analysis";
import { Separator } from "@/components/ui/separator";
import type { SavedAssessment, SampleLevel, SampleText } from "@/types/assessment";
import { type AssessmentFilter, filterWords } from "@/types/assessment";
import { cn } from "@/lib/utils";

const PAGE_SIZES = [10, 20, 30, 50, 100] as const;
const DEFAULT_PER_PAGE = 20;
// Finger must move this far (px) on the drag handle before a touch drag starts.
const TOUCH_DRAG_THRESHOLD = 8;
// Touch auto-scroll engages within this many px of the viewport top/bottom.
const TOUCH_DRAG_EDGE_ZONE = 80;
// Touch auto-scroll speed (px per frame) at the very edge, tapering to 0
// toward the zone's inner boundary.
const TOUCH_DRAG_MAX_SPEED = 14;
// Auto-scroll stays idle for this long (ms) after a drag starts, so grabbing
// a row that already sits inside an edge zone doesn't yank the page on grab.
const TOUCH_AUTOSCROLL_DELAY = 300;

interface GenerationRow {
  id: string;
  userName: string | null;
  email: string | null;
  title: string;
  voice: string;
  createdAt: string;
  ttsCost: string | null;
  cumulativeCost: string;
}

interface PurchaseRow {
  id: string;
  userName: string | null;
  email: string | null;
  planName: string;
  creditsAmount: number;
  amountHKD: number;
  status: string;
  createdAt: string;
}

interface SignInRow {
  id: string;
  userName: string | null;
  email: string | null;
  provider: string;
  createdAt: string;
}

interface AssessmentRow {
  id: string;
  userName: string | null;
  email: string | null;
  referenceText: string;
  durationMs: number;
  pronScore: number;
  accuracyScore: number;
  fluencyScore: number;
  completenessScore: number;
  prosodyScore: number | null;
  cost: number;
  createdAt: string;
  cumulativeCost: string;
}

type GenerationSortKey = "userName" | "createdAt" | "title" | "voice";
type PurchaseSortKey = "userName" | "createdAt" | "planName" | "amountHKD";
type SignInSortKey = "userName" | "createdAt";
type AssessmentSortKey = "userName" | "createdAt" | "pronScore" | "cost";

function formatDateHK(dateStr: string): string {
  return new Date(dateStr).toLocaleString("en-HK", {
    timeZone: "Asia/Hong_Kong",
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function SortIcon({ active, desc }: { active: boolean; desc: boolean }) {
  if (!active) return <ArrowUpDown className="ml-1 h-3 w-3 opacity-50" />;
  return desc ? (
    <ArrowDown className="ml-1 h-3 w-3" />
  ) : (
    <ArrowUp className="ml-1 h-3 w-3" />
  );
}

function SortableTh({
  label,
  sortKey,
  activeSortKey,
  isDesc,
  onSort,
}: {
  label: string;
  sortKey: string;
  activeSortKey: string;
  isDesc: boolean;
  onSort: (key: string) => void;
}) {
  return (
    <th
      className="p-3 text-left font-medium cursor-pointer select-none hover:bg-muted/80 transition-colors"
      onClick={() => onSort(sortKey)}
    >
      <span className="inline-flex items-center">
        {label}
        <SortIcon active={activeSortKey === sortKey} desc={isDesc} />
      </span>
    </th>
  );
}

function Pagination({
  page,
  total,
  perPage,
  onPageChange,
  onPerPageChange,
  perPageLabel,
  pageOfLabel,
}: {
  page: number;
  total: number;
  perPage: number;
  onPageChange: (p: number) => void;
  onPerPageChange: (pp: number) => void;
  perPageLabel: string;
  pageOfLabel: (page: number, total: number) => string;
}) {
  const totalPages = Math.max(1, Math.ceil(total / perPage));
  return (
    <div className="flex items-center justify-between gap-4 text-sm">
      <div className="flex items-center gap-2">
        <span className="text-muted-foreground">{perPageLabel}</span>
        <Select
          value={String(perPage)}
          onValueChange={(v) => onPerPageChange(Number(v))}
        >
          <SelectTrigger className="w-[70px] h-8">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {PAGE_SIZES.map((s) => (
              <SelectItem key={s} value={String(s)}>
                {s}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-muted-foreground">
          {pageOfLabel(page, totalPages)}
        </span>
        <Button
          variant="outline"
          size="icon"
          className="size-8"
          onClick={() => onPageChange(page - 1)}
          disabled={page <= 1}
        >
          <ChevronLeft className="size-4" />
        </Button>
        <Button
          variant="outline"
          size="icon"
          className="size-8"
          onClick={() => onPageChange(page + 1)}
          disabled={page >= totalPages}
        >
          <ChevronRight className="size-4" />
        </Button>
      </div>
    </div>
  );
}

export default function AdminDashboardPage() {
  const { t } = useUserSettings();
  const [generations, setGenerations] = useState<GenerationRow[]>([]);
  const [gTotal, setGTotal] = useState(0);
  const [purchases, setPurchases] = useState<PurchaseRow[]>([]);
  const [pTotal, setPTotal] = useState(0);
  const [signIns, setSignIns] = useState<SignInRow[]>([]);
  const [sTotal, setSTotal] = useState(0);
  const [assessmentRows, setAssessmentRows] = useState<AssessmentRow[]>([]);
  const [aTotal, setATotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [gSortBy, setGSortBy] = useState<GenerationSortKey>("createdAt");
  const [gSortDesc, setGSortDesc] = useState(true);
  const [gPage, setGPage] = useState(1);
  const [gPerPage, setGPerPage] = useState(DEFAULT_PER_PAGE);
  const [pSortBy, setPSortBy] = useState<PurchaseSortKey>("createdAt");
  const [pSortDesc, setPSortDesc] = useState(true);
  const [pPage, setPPage] = useState(1);
  const [pPerPage, setPPerPage] = useState(DEFAULT_PER_PAGE);
  const [sSortBy, setSSortBy] = useState<SignInSortKey>("createdAt");
  const [sSortDesc, setSSortDesc] = useState(true);
  const [sPage, setSPage] = useState(1);
  const [sPerPage, setSPerPage] = useState(DEFAULT_PER_PAGE);
  const [aSortBy, setASortBy] = useState<AssessmentSortKey>("createdAt");
  const [aSortDesc, setASortDesc] = useState(true);
  const [aPage, setAPage] = useState(1);
  const [aPerPage, setAPerPage] = useState(DEFAULT_PER_PAGE);
  const [aSearch, setASearch] = useState("");
  const initialLoad = useRef(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<{
    transcript: string;
    audioUrl: string;
    title: string;
    createdAt: string;
  } | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [selectedAssessmentId, setSelectedAssessmentId] = useState<string | null>(null);
  const [assessmentDetail, setAssessmentDetail] = useState<SavedAssessment | null>(null);
  const [assessmentDetailLoading, setAssessmentDetailLoading] = useState(false);
  const [assessmentErrorFilter, setAssessmentErrorFilter] = useState<AssessmentFilter>("All");

  // Sample texts management
  const [samples, setSamples] = useState<SampleText[]>([]);
  const [sampleLevelFilter, setSampleLevelFilter] = useState<"all" | SampleLevel>("all");
  const [sampleDialogOpen, setSampleDialogOpen] = useState(false);
  const [editingSample, setEditingSample] = useState<SampleText | null>(null);
  const [sampleForm, setSampleForm] = useState<{
    title: string;
    content: string;
    level: SampleLevel;
    sortOrder: number;
    enabled: boolean;
  }>({ title: "", content: "", level: "easy", sortOrder: 0, enabled: true });
  const [sampleSaving, setSampleSaving] = useState(false);
  const [deleteSampleTarget, setDeleteSampleTarget] = useState<SampleText | null>(null);
  const [sampleDeleting, setSampleDeleting] = useState(false);
  const [dragSampleId, setDragSampleId] = useState<string | null>(null);
  const [dragOverSampleId, setDragOverSampleId] = useState<string | null>(null);

  const handleAssessmentWordCost = useCallback((cost: number) => {
    setAssessmentDetail((prev) => {
      if (!prev) return prev;
      void fetch(`/api/assessment/${prev.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ additionalCost: cost }),
      });
      return { ...prev, cost: prev.cost + cost };
    });
  }, []);

  const loadSamples = useCallback(async () => {
    try {
      const res = await fetch("/api/admin/sample-texts");
      if (res.ok) {
        const data = (await res.json()) as { sampleTexts: SampleText[] };
        setSamples(data.sampleTexts || []);
      }
    } catch {}
  }, []);

  function openAddSample() {
    setEditingSample(null);
    const maxOrder = samples.reduce((max, s) => Math.max(max, s.sortOrder), 0);
    setSampleForm({
      title: "",
      content: "",
      level: "easy",
      sortOrder: maxOrder + 1,
      enabled: true,
    });
    setSampleDialogOpen(true);
  }

  function openEditSample(sample: SampleText) {
    setEditingSample(sample);
    setSampleForm({
      title: sample.title ?? "",
      content: sample.content,
      level: sample.level,
      sortOrder: sample.sortOrder,
      enabled: sample.enabled,
    });
    setSampleDialogOpen(true);
  }

  async function submitSample() {
    if (!sampleForm.content.trim() || sampleSaving) return;
    setSampleSaving(true);
    try {
      const res = await fetch(
        editingSample
          ? `/api/admin/sample-texts/${editingSample.id}`
          : "/api/admin/sample-texts",
        {
          method: editingSample ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: sampleForm.title.trim() || null,
            content: sampleForm.content.trim(),
            level: sampleForm.level,
            sortOrder: sampleForm.sortOrder,
            enabled: sampleForm.enabled,
          }),
        }
      );
      if (res.ok) {
        toast.success(editingSample ? t.admin.sampleUpdated : t.admin.sampleCreated);
        setSampleDialogOpen(false);
        void loadSamples();
      } else {
        toast.error(t.admin.sampleSaveFailed);
      }
    } catch {
      toast.error(t.admin.sampleSaveFailed);
    } finally {
      setSampleSaving(false);
    }
  }

  async function toggleSampleEnabled(sample: SampleText, enabled: boolean) {
    // Optimistic toggle; roll back if the server rejects it.
    setSamples((prev) =>
      prev.map((s) => (s.id === sample.id ? { ...s, enabled } : s))
    );
    try {
      const res = await fetch(`/api/admin/sample-texts/${sample.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      });
      if (!res.ok) throw new Error("Failed to toggle sample text");
    } catch {
      setSamples((prev) =>
        prev.map((s) => (s.id === sample.id ? { ...s, enabled: !enabled } : s))
      );
      toast.error(t.admin.sampleSaveFailed);
    }
  }

  async function confirmDeleteSample() {
    if (!deleteSampleTarget || sampleDeleting) return;
    setSampleDeleting(true);
    try {
      const res = await fetch(`/api/admin/sample-texts/${deleteSampleTarget.id}`, {
        method: "DELETE",
      });
      if (res.ok) {
        toast.success(t.admin.sampleDeleted);
        setDeleteSampleTarget(null);
        void loadSamples();
      } else {
        toast.error(t.admin.sampleDeleteFailed);
      }
    } catch {
      toast.error(t.admin.sampleDeleteFailed);
    } finally {
      setSampleDeleting(false);
    }
  }

  function clearSampleDrag() {
    stopTouchAutoScroll();
    setDragSampleId(null);
    setDragOverSampleId(null);
  }

  // Touch drag-and-drop: HTML5 drag events never fire on touch devices, so
  // the row handle runs a Pointer Events gesture instead (mouse still uses
  // native HTML5 drag). Pointer capture keeps the gesture on the handle, and
  // touch-action:none stops the page from scrolling mid-drag. While dragging,
  // a rAF loop auto-scrolls the page when the finger nears a viewport edge.
  const touchDragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    sampleId: string;
    started: boolean;
    startedAt: number;
  } | null>(null);
  const autoScrollFrameRef = useRef<number | null>(null);

  function stopTouchAutoScroll() {
    if (autoScrollFrameRef.current !== null) {
      cancelAnimationFrame(autoScrollFrameRef.current);
      autoScrollFrameRef.current = null;
    }
  }

  function findSampleRowAt(x: number, y: number): SampleText | null {
    const id = document
      .elementFromPoint(x, y)
      ?.closest("[data-sample-id]")
      ?.getAttribute("data-sample-id");
    return id ? (samples.find((s) => s.id === id) ?? null) : null;
  }

  // Sets the drop indicator unconditionally — React bails out when the value
  // is unchanged. The rAF tick runs in a fixed closure, so it must not
  // compare against captured state to decide whether to update.
  function updateTouchDragOver(x: number, y: number) {
    const st = touchDragRef.current;
    if (!st) return;
    const target = findSampleRowAt(x, y);
    setDragOverSampleId(target && target.id !== st.sampleId ? target.id : null);
  }

  function touchAutoScrollTick() {
    const st = touchDragRef.current;
    if (!st || !st.started) {
      autoScrollFrameRef.current = null;
      return;
    }
    let delta = 0;
    // Grace period so a row grabbed inside an edge zone (common on phones,
    // where the table sits low on screen) doesn't yank the page on grab.
    if (performance.now() - st.startedAt >= TOUCH_AUTOSCROLL_DELAY) {
      const edgeBottom = window.innerHeight - TOUCH_DRAG_EDGE_ZONE;
      const doc = document.documentElement;
      const y = st.lastY;
      if (y < TOUCH_DRAG_EDGE_ZONE && window.scrollY > 0) {
        delta = -Math.round(
          ((TOUCH_DRAG_EDGE_ZONE - y) / TOUCH_DRAG_EDGE_ZONE) *
            TOUCH_DRAG_MAX_SPEED
        );
      } else if (
        y > edgeBottom &&
        window.scrollY + window.innerHeight < doc.scrollHeight
      ) {
        delta = Math.round(
          ((y - edgeBottom) / TOUCH_DRAG_EDGE_ZONE) * TOUCH_DRAG_MAX_SPEED
        );
      }
    }
    if (delta !== 0) {
      window.scrollBy(0, delta);
      // Rows moved under a stationary finger — refresh the drop indicator.
      updateTouchDragOver(st.lastX, st.lastY);
    }
    autoScrollFrameRef.current = requestAnimationFrame(touchAutoScrollTick);
  }

  function startTouchAutoScroll() {
    if (autoScrollFrameRef.current === null) {
      autoScrollFrameRef.current = requestAnimationFrame(touchAutoScrollTick);
    }
  }

  function handleHandlePointerDown(e: ReactPointerEvent, sample: SampleText) {
    if (e.pointerType !== "touch") return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Pointer may already be inactive; the gesture just won't drag.
    }
    touchDragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      sampleId: sample.id,
      started: false,
      startedAt: 0,
    };
  }

  function handleHandlePointerMove(e: ReactPointerEvent) {
    const st = touchDragRef.current;
    if (!st || e.pointerId !== st.pointerId) return;
    st.lastX = e.clientX;
    st.lastY = e.clientY;
    if (!st.started) {
      // Threshold keeps taps and scroll gestures from starting a drag.
      if (
        Math.hypot(e.clientX - st.startX, e.clientY - st.startY) <
        TOUCH_DRAG_THRESHOLD
      ) {
        return;
      }
      st.started = true;
      st.startedAt = performance.now();
      setDragSampleId(st.sampleId);
      startTouchAutoScroll();
    }
    updateTouchDragOver(e.clientX, e.clientY);
  }

  // Shared by pointerup and pointercancel so an OS-level cancellation
  // (long-press menu, notification shade) mid-drag commits the pending move
  // at the finger's last position instead of silently discarding it.
  function finishTouchDrag(sampleId: string, x: number, y: number) {
    const target = findSampleRowAt(x, y);
    if (target) {
      handleSampleDrop(target, sampleId);
    } else {
      // Released outside the table — cancel the move.
      clearSampleDrag();
    }
  }

  function handleHandlePointerUp(e: ReactPointerEvent) {
    const st = touchDragRef.current;
    touchDragRef.current = null;
    if (!st || e.pointerId !== st.pointerId || !st.started) return;
    finishTouchDrag(st.sampleId, e.clientX, e.clientY);
  }

  function handleHandlePointerCancel(e: ReactPointerEvent) {
    const st = touchDragRef.current;
    touchDragRef.current = null;
    if (!st || e.pointerId !== st.pointerId || !st.started) return;
    finishTouchDrag(st.sampleId, st.lastX, st.lastY);
  }

  // Cancel a running auto-scroll loop if the component unmounts mid-drag.
  useEffect(() => {
    const frame = autoScrollFrameRef;
    const touch = touchDragRef;
    return () => {
      if (frame.current !== null) {
        cancelAnimationFrame(frame.current);
        frame.current = null;
      }
      touch.current = null;
    };
  }, []);

  // Android fires a long-press context menu (~500 ms of holding still) that
  // cancels the active pointer stream, killing a touch drag held mid-move.
  // Suppress it while a drag is live.
  useEffect(() => {
    const touch = touchDragRef;
    function preventContextMenu(e: MouseEvent) {
      if (touch.current?.started) e.preventDefault();
    }
    document.addEventListener("contextmenu", preventContextMenu);
    return () =>
      document.removeEventListener("contextmenu", preventContextMenu);
  }, []);

  // Reorders within the visible (possibly level-filtered) list, splices the
  // result back into the slots the subset occupied in the full list, and
  // renumbers sortOrder 1..N so it always stays a clean global sequence.
  function handleSampleDrop(target: SampleText, dragIdOverride?: string) {
    const dragId = dragIdOverride ?? dragSampleId;
    clearSampleDrag();
    if (!dragId || dragId === target.id) return;

    const visible = filteredSamples;
    const from = visible.findIndex((s) => s.id === dragId);
    const to = visible.findIndex((s) => s.id === target.id);
    if (from < 0 || to < 0) return;

    const reorderedVisible = [...visible];
    const [moved] = reorderedVisible.splice(from, 1);
    reorderedVisible.splice(to, 0, moved);

    const visibleIds = new Set(visible.map((s) => s.id));
    const merged: SampleText[] = [];
    let k = 0;
    for (const s of samples) {
      merged.push(visibleIds.has(s.id) ? reorderedVisible[k++] : s);
    }
    const renumbered = merged.map((s, i) => ({ ...s, sortOrder: i + 1 }));

    // renumbered[i] corresponds to samples[i] (same slots), so pair by index.
    // A row needs a PATCH when its id moved to a different slot OR its number
    // changed (e.g. sparse values densified). Comparing sortOrder values alone
    // would miss permutations entirely: renumbering is dense 1..N, so every
    // slot holds the same value before and after a reorder.
    const changed = renumbered.filter(
      (s, i) =>
        samples[i].id !== s.id || samples[i].sortOrder !== s.sortOrder
    );
    if (changed.length === 0) return;

    setSamples(renumbered); // optimistic; reconciled below
    void (async () => {
      try {
        const results = await Promise.all(
          changed.map((s) =>
            fetch(`/api/admin/sample-texts/${s.id}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ sortOrder: s.sortOrder }),
            })
          )
        );
        if (results.some((r) => !r.ok)) {
          toast.error(t.admin.sampleSaveFailed);
        }
      } catch {
        toast.error(t.admin.sampleSaveFailed);
      } finally {
        void loadSamples();
      }
    })();
  }

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    fetch(`/api/generations/${selectedId}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled && data) {
          const d = data as { transcript: string; audioUrl: string; title: string; createdAt: string };
          setDetail({
            transcript: d.transcript,
            audioUrl: d.audioUrl,
            title: d.title,
            createdAt: d.createdAt,
          });
        }
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => { cancelled = true; };
  }, [selectedId]);

  useEffect(() => {
    if (!selectedAssessmentId) {
      setAssessmentDetail(null);
      return;
    }
    let cancelled = false;
    setAssessmentDetailLoading(true);
    fetch(`/api/assessment/${selectedAssessmentId}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled && data) {
          setAssessmentDetail(data as SavedAssessment);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setAssessmentDetailLoading(false);
      });
    return () => { cancelled = true; };
  }, [selectedAssessmentId]);

  const toggleGSort = useCallback(
    (key: string) => {
      const k = key as GenerationSortKey;
      if (gSortBy === k) {
        setGSortDesc((prev) => !prev);
      } else {
        setGSortBy(k);
        setGSortDesc(false);
      }
      setGPage(1);
    },
    [gSortBy]
  );

  const togglePSort = useCallback(
    (key: string) => {
      const k = key as PurchaseSortKey;
      if (pSortBy === k) {
        setPSortDesc((prev) => !prev);
      } else {
        setPSortBy(k);
        setPSortDesc(false);
      }
      setPPage(1);
    },
    [pSortBy]
  );

  const toggleSSort = useCallback(
    (key: string) => {
      const k = key as SignInSortKey;
      if (sSortBy === k) {
        setSSortDesc((prev) => !prev);
      } else {
        setSSortBy(k);
        setSSortDesc(false);
      }
      setSPage(1);
    },
    [sSortBy]
  );

  const toggleASort = useCallback(
    (key: string) => {
      const k = key as AssessmentSortKey;
      if (aSortBy === k) {
        setASortDesc((prev) => !prev);
      } else {
        setASortBy(k);
        setASortDesc(false);
      }
      setAPage(1);
    },
    [aSortBy]
  );

  useEffect(() => {
    let cancelled = false;
    async function loadGenerations() {
      try {
        const params = new URLSearchParams({
          sortBy: gSortBy,
          sortOrder: gSortDesc ? "desc" : "asc",
          q: search,
          page: String(gPage),
          perPage: String(gPerPage),
        });
        const res = await fetch(`/api/admin/generations?${params}`);
        if (res.ok && !cancelled) {
          const data = (await res.json()) as { generations: GenerationRow[]; total: number };
          setGenerations(data.generations || []);
          setGTotal(data.total ?? 0);
        }
      } catch {}
    }

    async function loadPurchases() {
      try {
        const params = new URLSearchParams({
          sortBy: pSortBy,
          sortOrder: pSortDesc ? "desc" : "asc",
          page: String(pPage),
          perPage: String(pPerPage),
        });
        const res = await fetch(`/api/admin/purchases?${params}`);
        if (res.ok && !cancelled) {
          const data = (await res.json()) as { purchases: PurchaseRow[]; total: number };
          setPurchases(data.purchases || []);
          setPTotal(data.total ?? 0);
        }
      } catch {}
    }

    async function loadSignIns() {
      try {
        const params = new URLSearchParams({
          sortBy: sSortBy,
          sortOrder: sSortDesc ? "desc" : "asc",
          page: String(sPage),
          perPage: String(sPerPage),
        });
        const res = await fetch(`/api/admin/sign-ins?${params}`);
        if (res.ok && !cancelled) {
          const data = (await res.json()) as { signIns: SignInRow[]; total: number };
          setSignIns(data.signIns || []);
          setSTotal(data.total ?? 0);
        }
      } catch {}
    }

    async function loadAssessments() {
      try {
        const params = new URLSearchParams({
          sortBy: aSortBy,
          sortOrder: aSortDesc ? "desc" : "asc",
          q: aSearch,
          page: String(aPage),
          perPage: String(aPerPage),
        });
        const res = await fetch(`/api/admin/assessments?${params}`);
        if (res.ok && !cancelled) {
          const data = (await res.json()) as { assessments: AssessmentRow[]; total: number };
          setAssessmentRows(data.assessments || []);
          setATotal(data.total ?? 0);
        }
      } catch {}
    }

    if (initialLoad.current) {
      void Promise.all([loadGenerations(), loadPurchases(), loadSignIns(), loadAssessments(), loadSamples()]).finally(
        () => {
          if (!cancelled) {
            setLoading(false);
            initialLoad.current = false;
          }
        }
      );
    } else {
      void loadGenerations();
      void loadPurchases();
      void loadSignIns();
      void loadAssessments();
    }

    return () => {
      cancelled = true;
    };
  }, [gSortBy, gSortDesc, gPage, gPerPage, pSortBy, pSortDesc, pPage, pPerPage, sSortBy, sSortDesc, sPage, sPerPage, search, aSortBy, aSortDesc, aPage, aPerPage, aSearch, loadSamples]);

  const sampleLevelLabels: Record<SampleLevel, string> = {
    easy: t.assessment.levelEasy,
    medium: t.assessment.levelMedium,
    hard: t.assessment.levelHard,
  };
  const filteredSamples =
    sampleLevelFilter === "all"
      ? samples
      : samples.filter((s) => s.level === sampleLevelFilter);

  if (loading) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="flex items-center justify-center py-20">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          <span className="ml-2 text-muted-foreground">
            {t.admin.loading}
          </span>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-7xl">
      <div className="flex items-center gap-3 mb-6">
        <ShieldCheck className="size-6" />
        <h1 className="text-2xl font-bold">{t.admin.title}</h1>
      </div>

      <Tabs defaultValue="usage">
        <TabsList className="flex w-full h-auto">
          <TabsTrigger
            value="usage"
            className="flex-1 gap-0.5 px-1 py-1.5 text-[10px] sm:gap-1 sm:px-3 sm:text-xs sm:py-2"
          >
            <Volume2 className="hidden sm:inline size-3" />
            <span className="truncate">{t.admin.tabUsage}</span>
            <Badge
              variant="secondary"
              className="ml-0.5 h-4 min-w-4 px-1 text-[10px]"
            >
              {gTotal}
            </Badge>
          </TabsTrigger>
          <TabsTrigger
            value="assessments"
            className="flex-1 gap-0.5 px-1 py-1.5 text-[10px] sm:gap-1 sm:px-3 sm:text-xs sm:py-2"
          >
            <Mic className="hidden sm:inline size-3" />
            <span className="truncate">{t.admin.tabAssessments}</span>
            <Badge
              variant="secondary"
              className="ml-0.5 h-4 min-w-4 px-1 text-[10px]"
            >
              {aTotal}
            </Badge>
          </TabsTrigger>
          <TabsTrigger
            value="samples"
            className="flex-1 gap-0.5 px-1 py-1.5 text-[10px] sm:gap-1 sm:px-3 sm:text-xs sm:py-2"
          >
            <BookOpen className="hidden sm:inline size-3" />
            <span className="truncate">{t.admin.tabSamples}</span>
            <Badge
              variant="secondary"
              className="ml-0.5 h-4 min-w-4 px-1 text-[10px]"
            >
              {samples.length}
            </Badge>
          </TabsTrigger>
          <TabsTrigger
            value="purchases"
            className="flex-1 gap-0.5 px-1 py-1.5 text-[10px] sm:gap-1 sm:px-3 sm:text-xs sm:py-2"
          >
            <ShoppingCart className="hidden sm:inline size-3" />
            <span className="truncate">{t.admin.tabPurchases}</span>
            <Badge
              variant="secondary"
              className="ml-0.5 h-4 min-w-4 px-1 text-[10px]"
            >
              {pTotal}
            </Badge>
          </TabsTrigger>
          <TabsTrigger
            value="signins"
            className="flex-1 gap-0.5 px-1 py-1.5 text-[10px] sm:gap-1 sm:px-3 sm:text-xs sm:py-2"
          >
            <LogIn className="hidden sm:inline size-3" />
            <span className="truncate">{t.admin.tabSignIns}</span>
            <Badge
              variant="secondary"
              className="ml-0.5 h-4 min-w-4 px-1 text-[10px]"
            >
              {sTotal}
            </Badge>
          </TabsTrigger>
        </TabsList>

        <TabsContent value="usage" className="mt-4 space-y-4">
          <div className="relative max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              type="text"
              placeholder={t.admin.searchPlaceholder}
              value={search}
              onChange={(e) => { setSearch(e.target.value); setGPage(1); }}
              className="pl-9"
            />
          </div>

          {generations.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  {search
                    ? t.admin.noUsageMatch.replace("{search}", search)
                    : t.admin.noUsage}
                </p>
              </CardContent>
            </Card>
          ) : (
            <>
              <div className="rounded-md border overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b bg-muted/50">
                      <SortableTh
                        label={t.admin.colUser}
                        sortKey="userName"
                        activeSortKey={gSortBy}
                        isDesc={gSortDesc}
                        onSort={toggleGSort}
                      />
                      <SortableTh
                        label={t.admin.colDate}
                        sortKey="createdAt"
                        activeSortKey={gSortBy}
                        isDesc={gSortDesc}
                        onSort={toggleGSort}
                      />
                      <SortableTh
                        label={t.admin.colTitle}
                        sortKey="title"
                        activeSortKey={gSortBy}
                        isDesc={gSortDesc}
                        onSort={toggleGSort}
                      />
                      <SortableTh
                        label={t.admin.colVoice}
                        sortKey="voice"
                        activeSortKey={gSortBy}
                        isDesc={gSortDesc}
                        onSort={toggleGSort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colCost}
                      </th>
                      <th className="p-3 text-left font-medium">
                        {t.admin.colCumulative}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {generations.map((g) => (
                      <tr
                        key={g.id}
                        className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                      >
                        <td className="p-3">
                          <div className="font-medium">
                            {g.userName || "Unknown"}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            {g.email}
                          </div>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          {formatDateHK(g.createdAt)}
                        </td>
                        <td className="p-3 max-w-[300px]">
                          <button
                            type="button"
                            className="text-left truncate hover:underline cursor-pointer w-full"
                            onClick={() => setSelectedId(g.id)}
                          >
                            {g.title}
                          </button>
                        </td>
                        <td className="p-3">
                          <Badge variant="secondary" className="capitalize">
                            {g.voice}
                          </Badge>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          {g.ttsCost ? (
                            <span className="text-sm">
                              HK${g.ttsCost}
                            </span>
                          ) : (
                            <span className="text-muted-foreground">—</span>
                          )}
                        </td>
                        <td className="p-3 whitespace-nowrap text-sm font-medium">
                          HK${parseFloat(g.cumulativeCost).toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                page={gPage}
                total={gTotal}
                perPage={gPerPage}
                onPageChange={setGPage}
                onPerPageChange={(pp) => { setGPerPage(pp); setGPage(1); }}
                perPageLabel={t.admin.perPage}
                pageOfLabel={(p, tp) => t.admin.pageOf.replace("{page}", String(p)).replace("{total}", String(tp))}
              />
            </>
          )}
        </TabsContent>

        <TabsContent value="assessments" className="mt-4 space-y-4">
          <div className="relative max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              type="text"
              placeholder={t.admin.searchAssessments}
              value={aSearch}
              onChange={(e) => { setASearch(e.target.value); setAPage(1); }}
              className="pl-9"
            />
          </div>

          {assessmentRows.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  {aSearch
                    ? t.admin.noAssessmentsMatch.replace("{search}", aSearch)
                    : t.admin.noAssessments}
                </p>
              </CardContent>
            </Card>
          ) : (
            <>
              <div className="rounded-md border overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b bg-muted/50">
                      <SortableTh
                        label={t.admin.colUser}
                        sortKey="userName"
                        activeSortKey={aSortBy}
                        isDesc={aSortDesc}
                        onSort={toggleASort}
                      />
                      <SortableTh
                        label={t.admin.colDate}
                        sortKey="createdAt"
                        activeSortKey={aSortBy}
                        isDesc={aSortDesc}
                        onSort={toggleASort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colReferenceText}
                      </th>
                      <SortableTh
                        label={t.admin.colPronScore}
                        sortKey="pronScore"
                        activeSortKey={aSortBy}
                        isDesc={aSortDesc}
                        onSort={toggleASort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colDuration}
                      </th>
                      <SortableTh
                        label={t.admin.colSttCost}
                        sortKey="cost"
                        activeSortKey={aSortBy}
                        isDesc={aSortDesc}
                        onSort={toggleASort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colCumulative}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {assessmentRows.map((a) => (
                      <tr
                        key={a.id}
                        className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                      >
                        <td className="p-3">
                          <div className="font-medium">
                            {a.userName || "Unknown"}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            {a.email}
                          </div>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          {formatDateHK(a.createdAt)}
                        </td>
                        <td className="p-3 max-w-[250px]">
                          <button
                            type="button"
                            className="text-left truncate hover:underline cursor-pointer w-full"
                            onClick={() => setSelectedAssessmentId(a.id)}
                          >
                            {a.referenceText}
                          </button>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          <Badge
                            className={cn(
                              "font-semibold tabular-nums",
                              a.pronScore >= 80
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 hover:bg-emerald-500/25"
                                : a.pronScore >= 60
                                  ? "bg-amber-500/15 text-amber-700 dark:text-amber-400 hover:bg-amber-500/25"
                                  : "bg-red-500/15 text-red-700 dark:text-red-400 hover:bg-red-500/25",
                            )}
                          >
                            {Math.round(a.pronScore)}
                          </Badge>
                        </td>
                        <td className="p-3 whitespace-nowrap text-xs">
                          {(a.durationMs / 1000).toFixed(1)}s
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          HK${a.cost.toFixed(2)}
                        </td>
                        <td className="p-3 whitespace-nowrap text-sm font-medium">
                          HK${parseFloat(a.cumulativeCost).toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                page={aPage}
                total={aTotal}
                perPage={aPerPage}
                onPageChange={setAPage}
                onPerPageChange={(pp) => { setAPerPage(pp); setAPage(1); }}
                perPageLabel={t.admin.perPage}
                pageOfLabel={(p, tp) => t.admin.pageOf.replace("{page}", String(p)).replace("{total}", String(tp))}
              />
            </>
          )}
        </TabsContent>

        <TabsContent value="samples" className="mt-4 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <Select
              value={sampleLevelFilter}
              onValueChange={(v) => setSampleLevelFilter(v as "all" | SampleLevel)}
            >
              <SelectTrigger className="w-40">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">{t.admin.allLevels}</SelectItem>
                <SelectItem value="easy">{t.assessment.levelEasy}</SelectItem>
                <SelectItem value="medium">{t.assessment.levelMedium}</SelectItem>
                <SelectItem value="hard">{t.assessment.levelHard}</SelectItem>
              </SelectContent>
            </Select>
            <Button onClick={openAddSample} className="gap-1.5">
              <Plus className="size-4" />
              {t.admin.addSample}
            </Button>
          </div>

          {samples.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">{t.admin.noSamples}</p>
              </CardContent>
            </Card>
          ) : filteredSamples.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  {t.admin.noSamplesForLevel.replace(
                    "{level}",
                    sampleLevelLabels[sampleLevelFilter as SampleLevel]
                  )}
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="rounded-md border overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b bg-muted/50">
                    <th className="p-3 w-8" aria-hidden="true" />
                    <th className="p-3 text-left font-medium">
                      {t.admin.colSampleContent}
                    </th>
                    <th className="p-3 text-left font-medium">
                      {t.admin.colSampleLevel}
                    </th>
                    <th className="p-3 text-left font-medium">
                      {t.admin.colSampleOrder}
                    </th>
                    <th className="p-3 text-left font-medium">
                      {t.admin.colSampleEnabled}
                    </th>
                    <th className="p-3 text-left font-medium">
                      {t.admin.colDate}
                    </th>
                    <th className="p-3 text-right font-medium">
                      {t.admin.colActions}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSamples.map((s) => (
                    <tr
                      key={s.id}
                      data-sample-id={s.id}
                      draggable
                      onDragStart={(e) => {
                        // setData is required for Firefox to initiate the drag.
                        e.dataTransfer.effectAllowed = "move";
                        e.dataTransfer.setData("text/plain", s.id);
                        setDragSampleId(s.id);
                      }}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = "move";
                        if (dragOverSampleId !== s.id) setDragOverSampleId(s.id);
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        handleSampleDrop(s);
                      }}
                      onDragEnd={clearSampleDrag}
                      className={cn(
                        "border-b last:border-0 hover:bg-muted/30 transition-colors cursor-grab",
                        dragSampleId === s.id && "opacity-50 cursor-grabbing",
                        dragOverSampleId === s.id &&
                          dragSampleId !== null &&
                          dragSampleId !== s.id &&
                          "bg-muted/60 shadow-[inset_0_2px_0_0_var(--primary)]"
                      )}
                    >
                      <td className="p-3 w-8 text-muted-foreground">
                        <span
                          className="flex touch-none select-none items-center justify-center"
                          style={{ WebkitTouchCallout: "none" }}
                          title={t.admin.sampleDragHint}
                          onPointerDown={(e) => handleHandlePointerDown(e, s)}
                          onPointerMove={handleHandlePointerMove}
                          onPointerUp={handleHandlePointerUp}
                          onPointerCancel={handleHandlePointerCancel}
                          onContextMenu={(e) => e.preventDefault()}
                        >
                          <GripVertical className="size-3.5" aria-hidden="true" />
                        </span>
                      </td>
                      <td className="p-3 max-w-[420px]">
                        <div className="font-medium truncate">
                          {s.title || s.content}
                        </div>
                        {s.title && (
                          <div className="text-xs text-muted-foreground truncate">
                            {s.content}
                          </div>
                        )}
                      </td>
                      <td className="p-3">
                        <Badge
                          className={cn(
                            "capitalize",
                            s.level === "easy"
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 hover:bg-emerald-500/25"
                              : s.level === "medium"
                                ? "bg-amber-500/15 text-amber-700 dark:text-amber-400 hover:bg-amber-500/25"
                                : "bg-red-500/15 text-red-700 dark:text-red-400 hover:bg-red-500/25",
                          )}
                        >
                          {sampleLevelLabels[s.level]}
                        </Badge>
                      </td>
                      <td className="p-3 tabular-nums">{s.sortOrder}</td>
                      <td className="p-3">
                        <button
                          type="button"
                          className="cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                          onClick={() => void toggleSampleEnabled(s, !s.enabled)}
                          aria-pressed={s.enabled}
                          aria-label={t.admin.sampleEnabled}
                        >
                          <Badge variant={s.enabled ? "default" : "outline"}>
                            {s.enabled
                              ? t.admin.sampleEnabledOn
                              : t.admin.sampleEnabledOff}
                          </Badge>
                        </button>
                      </td>
                      <td className="p-3 whitespace-nowrap">
                        {formatDateHK(s.createdAt)}
                      </td>
                      <td className="p-3">
                        <div className="flex items-center justify-end gap-1">
                          <Button
                            variant="ghost"
                            size="icon"
                            className="size-8"
                            onClick={() => openEditSample(s)}
                            aria-label={t.admin.edit}
                          >
                            <Pencil className="size-3.5" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="size-8 text-destructive hover:text-destructive"
                            onClick={() => setDeleteSampleTarget(s)}
                            aria-label={t.common.delete}
                          >
                            <Trash2 className="size-3.5" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </TabsContent>

        <TabsContent value="purchases" className="mt-4 space-y-4">
          {purchases.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">{t.admin.noPurchases}</p>
              </CardContent>
            </Card>
          ) : (
            <>
              <div className="rounded-md border overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b bg-muted/50">
                      <SortableTh
                        label={t.admin.colUser}
                        sortKey="userName"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label={t.admin.colDate}
                        sortKey="createdAt"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label={t.admin.colPackage}
                        sortKey="planName"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label={t.admin.colAmount}
                        sortKey="amountHKD"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colCredits}
                      </th>
                      <th className="p-3 text-left font-medium">
                        {t.admin.colStatus}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {purchases.map((p) => (
                      <tr
                        key={p.id}
                        className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                      >
                        <td className="p-3">
                          <div className="font-medium">
                            {p.userName || "Unknown"}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            {p.email}
                          </div>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          {formatDateHK(p.createdAt)}
                        </td>
                        <td className="p-3">{p.planName}</td>
                        <td className="p-3 whitespace-nowrap font-medium">
                          HK${p.amountHKD.toFixed(2)}
                        </td>
                        <td className="p-3">{p.creditsAmount}</td>
                        <td className="p-3">
                          <Badge
                            variant={
                              p.status === "completed"
                                ? "default"
                                : p.status === "pending"
                                  ? "secondary"
                                  : "destructive"
                            }
                          >
                            {p.status}
                          </Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                page={pPage}
                total={pTotal}
                perPage={pPerPage}
                onPageChange={setPPage}
                onPerPageChange={(pp) => { setPPerPage(pp); setPPage(1); }}
                perPageLabel={t.admin.perPage}
                pageOfLabel={(p, tp) => t.admin.pageOf.replace("{page}", String(p)).replace("{total}", String(tp))}
              />
            </>
          )}
        </TabsContent>

        <TabsContent value="signins" className="mt-4 space-y-4">
          {signIns.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">{t.admin.noSignIns}</p>
              </CardContent>
            </Card>
          ) : (
            <>
              <div className="rounded-md border overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b bg-muted/50">
                      <SortableTh
                        label={t.admin.colUser}
                        sortKey="userName"
                        activeSortKey={sSortBy}
                        isDesc={sSortDesc}
                        onSort={toggleSSort}
                      />
                      <SortableTh
                        label={t.admin.colDateTime}
                        sortKey="createdAt"
                        activeSortKey={sSortBy}
                        isDesc={sSortDesc}
                        onSort={toggleSSort}
                      />
                      <th className="p-3 text-left font-medium">
                        {t.admin.colProvider}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {signIns.map((s) => (
                      <tr
                        key={s.id}
                        className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                      >
                        <td className="p-3">
                          <div className="font-medium">
                            {s.userName || "Unknown"}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            {s.email}
                          </div>
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          {formatDateHK(s.createdAt)}
                        </td>
                        <td className="p-3">
                          <Badge variant="secondary">{s.provider}</Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                page={sPage}
                total={sTotal}
                perPage={sPerPage}
                onPageChange={setSPage}
                onPerPageChange={(pp) => { setSPerPage(pp); setSPage(1); }}
                perPageLabel={t.admin.perPage}
                pageOfLabel={(p, tp) => t.admin.pageOf.replace("{page}", String(p)).replace("{total}", String(tp))}
              />
            </>
          )}
        </TabsContent>
      </Tabs>

      <Dialog open={!!selectedId} onOpenChange={(open) => { if (!open) setSelectedId(null); }}>
        <DialogContent className="max-w-2xl max-h-[85vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{detail?.title}</DialogTitle>
          </DialogHeader>
          {detailLoading ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
            </div>
          ) : !detail ? (
            <div className="flex items-center justify-center py-8 text-muted-foreground">
              {t.admin.notFound}
            </div>
          ) : (
            <div className="space-y-4">
              <AudioPlayer src={detail.audioUrl} createdAt={detail.createdAt} />
              <div>
                <h3 className="text-sm font-medium mb-2">{t.admin.sourceText}</h3>
                <pre className="text-sm whitespace-pre-wrap bg-muted/50 rounded-md p-4 max-h-[40vh] overflow-y-auto">
                  {detail.transcript}
                </pre>
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>

      <Dialog open={!!selectedAssessmentId} onOpenChange={(open) => { if (!open) setSelectedAssessmentId(null); }}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{t.admin.assessmentDetail}</DialogTitle>
          </DialogHeader>
          {assessmentDetailLoading ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
            </div>
          ) : !assessmentDetail ? (
            <div className="flex items-center justify-center py-8 text-muted-foreground">
              {t.admin.notFound}
            </div>
          ) : (
            (() => {
              const scores = {
                AccuracyScore: assessmentDetail.accuracyScore,
                FluencyScore: assessmentDetail.fluencyScore,
                CompletenessScore: assessmentDetail.completenessScore,
                ProsodyScore: assessmentDetail.prosodyScore ?? 0,
                PronScore: assessmentDetail.pronScore,
              };
              const words = assessmentDetail.words;
              const filteredWords = filterWords(words, assessmentErrorFilter);
              return (
                <div className="space-y-4">
                  <ScoreOverview scores={scores} t={t.assessment} />

                  <Separator />

                  {assessmentDetail.audioPath && (
                    <div className="space-y-3">
                      <h3 className="text-sm font-semibold">{t.assessment.yourRecording}</h3>
                      <Card>
                        <CardContent className="flex items-center gap-3 py-3">
                          <audio controls className="w-full" preload="metadata">
                            <source
                              src={`/api/assessment/${selectedAssessmentId}/audio`}
                            />
                          </audio>
                        </CardContent>
                      </Card>
                    </div>
                  )}

                  <Separator />

                  <div className="space-y-3">
                    <h3 className="text-sm font-semibold">{t.assessment.recognizedText}</h3>
                    <TranscriptView words={words} t={t.assessment} onCostUpdate={handleAssessmentWordCost} />
                  </div>

                  <Separator />

                  <div className="space-y-3">
                    <h3 className="text-sm font-semibold">{t.assessment.errorSummary}</h3>
                    <ErrorSummary
                      words={words}
                      t={t.assessment}
                      filter={assessmentErrorFilter}
                      onFilterChange={setAssessmentErrorFilter}
                    />
                  </div>

                  <Separator />

                  <Tabs defaultValue="word">
                    <div className="flex items-center justify-between">
                      <h3 className="text-sm font-semibold">{t.assessment.granularity}</h3>
                      <TabsList>
                        <TabsTrigger value="fulltext">{t.assessment.granCoach}</TabsTrigger>
                        <TabsTrigger value="word">{t.assessment.granWord}</TabsTrigger>
                        <TabsTrigger value="phoneme">{t.assessment.granPhoneme}</TabsTrigger>
                        <TabsTrigger value="stress">{t.assessment.granStress}</TabsTrigger>
                      </TabsList>
                    </div>

                    <TabsContent value="fulltext">
                      <div className="rounded-lg border p-4">
                        <FeedbackCard
                          assessmentId={assessmentDetail.id}
                          initialFeedback={assessmentDetail.feedback ?? undefined}
                          t={t.assessment}
                          onCostUpdate={() => { void fetch(`/api/assessment/${assessmentDetail.id}`).then((res) => (res.ok ? res.json() : null)).then((data) => { if (data) setAssessmentDetail(data as SavedAssessment); }); }}
                        />
                      </div>
                    </TabsContent>

                    <TabsContent value="word">
                      <div className="max-h-96 overflow-y-auto">
                        <WordDetail words={filteredWords} t={t.assessment} onCostUpdate={handleAssessmentWordCost} />
                      </div>
                    </TabsContent>

                    <TabsContent value="phoneme">
                      <div className="max-h-96 overflow-y-auto">
                        <PhonemeAnalysis words={filteredWords} t={t.assessment} onCostUpdate={handleAssessmentWordCost} />
                      </div>
                    </TabsContent>

                    <TabsContent value="stress">
                      <div className="max-h-96 overflow-y-auto">
                        <StressAnalysis stress={assessmentDetail.stress} t={t.assessment} onCostUpdate={handleAssessmentWordCost} />
                      </div>
                    </TabsContent>
                  </Tabs>

                  <Separator />

                  <ReferenceAudioSection referenceText={assessmentDetail.referenceText} t={t.assessment} assessmentId={assessmentDetail.id} hasReferenceAudio={!!assessmentDetail.referenceAudioPath} referenceSegments={assessmentDetail.referenceSegments} onCostUpdate={() => { void fetch(`/api/assessment/${assessmentDetail.id}`).then((res) => (res.ok ? res.json() : null)).then((data) => { if (data) setAssessmentDetail(data as SavedAssessment); }); }} />

                  <div className="flex items-center gap-3 text-xs text-muted-foreground">
                    <span className="flex items-center gap-1">
                      <Clock className="size-3" />
                      {formatDateHK(assessmentDetail.createdAt)}
                    </span>
                    <Badge variant="outline">{t.assessment.score.replace("{score}", String(Math.round(assessmentDetail.pronScore)))}</Badge>
                    <Badge variant="outline">
                      {t.assessment.duration.replace("{seconds}", String(Math.round(assessmentDetail.durationMs / 1000)))}
                    </Badge>
                    <span className="flex items-center gap-1">
                      <Coins className="size-3" />
                      HK${assessmentDetail.cost.toFixed(2)}
                    </span>
                  </div>
                </div>
              );
            })()
          )}
        </DialogContent>
      </Dialog>

      <Dialog open={sampleDialogOpen} onOpenChange={setSampleDialogOpen}>
        <DialogContent className="max-w-lg max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>
              {editingSample ? t.admin.editSample : t.admin.addSample}
            </DialogTitle>
            <DialogDescription>{t.admin.samplesDescription}</DialogDescription>
          </DialogHeader>
          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="sample-title">{t.admin.sampleTitle}</Label>
              <Input
                id="sample-title"
                value={sampleForm.title}
                onChange={(e) =>
                  setSampleForm((f) => ({ ...f, title: e.target.value }))
                }
                placeholder={t.admin.sampleTitlePlaceholder}
                maxLength={120}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sample-content">
                {t.admin.sampleContent}{" "}
                <span className="text-destructive">*</span>
              </Label>
              <Textarea
                id="sample-content"
                rows={4}
                value={sampleForm.content}
                onChange={(e) =>
                  setSampleForm((f) => ({ ...f, content: e.target.value }))
                }
                placeholder={t.admin.sampleContentPlaceholder}
                maxLength={2000}
              />
              <p className="text-xs text-muted-foreground">
                {sampleForm.content.length}/2000
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label>{t.admin.sampleLevel}</Label>
                <Select
                  value={sampleForm.level}
                  onValueChange={(v) =>
                    setSampleForm((f) => ({ ...f, level: v as SampleLevel }))
                  }
                >
                  <SelectTrigger className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="easy">{t.assessment.levelEasy}</SelectItem>
                    <SelectItem value="medium">{t.assessment.levelMedium}</SelectItem>
                    <SelectItem value="hard">{t.assessment.levelHard}</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="sample-order">{t.admin.sampleOrder}</Label>
                <Input
                  id="sample-order"
                  type="number"
                  min={0}
                  step={1}
                  value={String(sampleForm.sortOrder)}
                  onChange={(e) =>
                    setSampleForm((f) => ({
                      ...f,
                      sortOrder: Math.max(0, parseInt(e.target.value || "0", 10) || 0),
                    }))
                  }
                />
                <p className="text-xs text-muted-foreground">
                  {t.admin.sampleOrderDesc}
                </p>
              </div>
            </div>
            <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
              <div className="min-w-0">
                <p className="text-sm font-medium">{t.admin.sampleEnabled}</p>
                <p className="text-xs text-muted-foreground">
                  {t.admin.sampleEnabledDesc}
                </p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={sampleForm.enabled}
                aria-label={t.admin.sampleEnabled}
                disabled={sampleSaving}
                onClick={() =>
                  setSampleForm((f) => ({ ...f, enabled: !f.enabled }))
                }
                className={cn(
                  "inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-50",
                  sampleForm.enabled ? "bg-primary" : "bg-input"
                )}
              >
                <span
                  className={cn(
                    "pointer-events-none block size-4 rounded-full bg-background shadow-sm transition-transform",
                    sampleForm.enabled ? "translate-x-[18px]" : "translate-x-0.5"
                  )}
                />
              </button>
            </div>
          </div>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setSampleDialogOpen(false)}
              disabled={sampleSaving}
            >
              {t.common.cancel}
            </Button>
            <Button
              onClick={() => void submitSample()}
              disabled={sampleSaving || !sampleForm.content.trim()}
            >
              {sampleSaving && <Loader2 className="size-4 animate-spin" />}
              {t.common.save}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog
        open={!!deleteSampleTarget}
        onOpenChange={(open) => {
          if (!open) setDeleteSampleTarget(null);
        }}
      >
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{t.common.delete}</DialogTitle>
            <DialogDescription>{t.admin.sampleDeleteConfirm}</DialogDescription>
          </DialogHeader>
          {deleteSampleTarget && (
            <div className="rounded-md bg-muted/50 p-3 text-sm">
              <div className="font-medium truncate">
                {deleteSampleTarget.title || deleteSampleTarget.content}
              </div>
              {deleteSampleTarget.title && (
                <div className="text-xs text-muted-foreground line-clamp-2">
                  {deleteSampleTarget.content}
                </div>
              )}
            </div>
          )}
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setDeleteSampleTarget(null)}
              disabled={sampleDeleting}
            >
              {t.common.cancel}
            </Button>
            <Button
              variant="destructive"
              onClick={() => void confirmDeleteSample()}
              disabled={sampleDeleting}
            >
              {sampleDeleting && <Loader2 className="size-4 animate-spin" />}
              {t.common.delete}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
