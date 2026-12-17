"use client";

import { useState, useEffect, useRef } from "react";
import { Volume2, Loader2, ChevronDown } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useCredits } from "@/hooks/use-credits";
import { VoiceSelect } from "@/components/voice-select";
import { SpeedSlider } from "@/components/speed-slider";
import { AudioPlayer } from "@/components/audio-player";
import { KaraokeText } from "@/components/karaoke-text";
import type { Segment } from "@/types/karaoke";

/** Reference audio generated in this session (audio path, karaoke segments and TTS cost). */
export interface GeneratedReferenceAudio {
  audioPath: string;
  segments: Segment[];
  cost: number;
}

interface ReferenceAudioSectionProps {
  referenceText: string;
  t: Record<string, string>;
  assessmentId?: string;
  hasReferenceAudio?: boolean;
  /** Karaoke segments persisted with the assessment's reference audio. */
  referenceSegments?: Segment[] | null;
  /** True while the microphone is recording — pauses playback so the recording stays clean. */
  paused?: boolean;
  onCostUpdate?: (cost: number) => void;
  /** Called after a successful generation so the parent can attach the audio to a not-yet-saved assessment. */
  onGenerated?: (info: GeneratedReferenceAudio) => void;
  /** Render the heading as a toggle and hide the body until expanded (used on the assessment form). */
  collapsible?: boolean;
}

export function ReferenceAudioSection({ referenceText, t, assessmentId, hasReferenceAudio, referenceSegments, paused, onCostUpdate, onGenerated, collapsible = false }: ReferenceAudioSectionProps) {
  const [open, setOpen] = useState(true);
  const [refAudioUrl, setRefAudioUrl] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [voice, setVoice] = useState("Female 1");
  const [speed, setSpeed] = useState(100);
  const [refSegments, setRefSegments] = useState<Segment[]>([]);
  const [generatedText, setGeneratedText] = useState("");
  const [refCurrentTime, setRefCurrentTime] = useState(0);
  const [refIsPlaying, setRefIsPlaying] = useState(false);
  const [karaokeActive, setKaraokeActive] = useState(false);
  // Set when the user generates audio in this session. The assessment-detail
  // refetch after PATCH can flip hasReferenceAudio to true and re-fire the
  // effect below — without this guard the player src would be swapped
  // mid-playback, interrupting the audio and resetting karaoke timing.
  const generatedUrlRef = useRef<string | null>(null);
  const { refreshBalance } = useCredits();

  useEffect(() => {
    if (refIsPlaying) {
      setKaraokeActive(true);
    }
  }, [refIsPlaying]);

  // Recording started — hide the frozen karaoke view along with the paused playback.
  useEffect(() => {
    if (paused) setKaraokeActive(false);
  }, [paused]);

  // Switching to a different assessment (e.g. admin detail view) — drop
  // session-generated audio state so persisted data for the new record
  // takes over cleanly.
  useEffect(() => {
    generatedUrlRef.current = null;
    setRefSegments([]);
    setKaraokeActive(false);
  }, [assessmentId]);

  useEffect(() => {
    if (!assessmentId) return;
    if (hasReferenceAudio === false) return;
    const audioUrl = `/api/assessment/${assessmentId}/reference-audio`;
    if (hasReferenceAudio === true) {
      if (!generatedUrlRef.current) setRefAudioUrl(audioUrl);
      return;
    }
    let cancelled = false;
    fetch(audioUrl, { method: "HEAD" }).then((res) => {
      if (!cancelled && res.ok) {
        setRefAudioUrl(audioUrl);
      }
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [assessmentId, hasReferenceAudio]);

  async function handleGenerate() {
    if (!referenceText.trim()) return;
    setIsGenerating(true);
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: referenceText.trim(), voice, speed }),
      });
      if (!res.ok) {
        const err = (await res.json()) as { error?: string };
        throw new Error(err.error || "Generation failed");
      }
      const data = (await res.json()) as { audioUrl: string; audioPath: string; ttsCost: string; segments?: Segment[] };
      if (refAudioUrl && refAudioUrl.startsWith("blob:")) URL.revokeObjectURL(refAudioUrl);
      setRefAudioUrl(data.audioUrl);
      generatedUrlRef.current = data.audioUrl;
      setRefSegments(data.segments ?? []);
      setGeneratedText(referenceText.trim());
      void refreshBalance();
      const cost = parseFloat(data.ttsCost ?? "0");
      onCostUpdate?.(cost);
      onGenerated?.({ audioPath: data.audioPath, segments: data.segments ?? [], cost });
      toast.info(
        (t.referenceAudioCost ?? "Reference audio generated — HK${cost} deducted")
          .replace("${cost}", data.ttsCost ?? "0.00")
      );

      if (assessmentId && data.audioPath) {
        await fetch(`/api/assessment/${assessmentId}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            referenceAudioPath: data.audioPath,
            referenceSegments: data.segments ?? [],
            additionalCost: cost,
          }),
        });
      }
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Generation failed");
    } finally {
      setIsGenerating(false);
    }
  }

  function toggleOpen() {
    // Collapsing unmounts the player (stopping playback) — drop the frozen
    // karaoke view with it so re-expanding starts from a clean player state.
    if (open) setKaraokeActive(false);
    setOpen(!open);
  }

  const heading = (
    <>
      <span className="min-w-0 flex-1">
        <span className="block text-sm font-semibold">{t.listenToReference}</span>
        <span className="block text-xs text-muted-foreground">{t.listenToReferenceDesc}</span>
      </span>
      {collapsible && (
        <ChevronDown
          className={cn("size-4 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")}
        />
      )}
    </>
  );

  const body = (
    <>
      {refAudioUrl && (
        <div className="space-y-3">
          {(karaokeActive && (refSegments.length > 0 || (referenceSegments?.length ?? 0) > 0)) ? (
            <div className="rounded-lg border p-4">
              <KaraokeText
                text={refSegments.length > 0 ? generatedText : referenceText.trim()}
                segments={refSegments.length > 0 ? refSegments : referenceSegments!}
                currentTime={refCurrentTime}
                isPlaying={refIsPlaying}
              />
            </div>
          ) : null}
          <AudioPlayer
            src={refAudioUrl}
            paused={paused}
            onTimeUpdate={setRefCurrentTime}
            onPlayStateChange={setRefIsPlaying}
            onStop={() => setKaraokeActive(false)}
            onEnded={() => setKaraokeActive(false)}
          />
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2">
        <VoiceSelect value={voice} onValueChange={setVoice} />
        <SpeedSlider value={speed} onValueChange={setSpeed} />
      </div>

      <Button
        onClick={() => void handleGenerate()}
        disabled={isGenerating || !referenceText.trim()}
        className="w-full"
      >
        {isGenerating ? (
          <>
            <Loader2 className="size-4 animate-spin" />
            {t.generatingReferenceAudio}
          </>
        ) : (
          <>
            <Volume2 className="size-4" />
            {t.generateReferenceAudio}
          </>
        )}
      </Button>
    </>
  );

  if (collapsible) {
    return (
      <div className="space-y-4">
        <button
          type="button"
          aria-expanded={open}
          onClick={toggleOpen}
          className="-mx-1 flex w-full items-center gap-2 rounded-md px-1 py-0.5 text-left transition-colors hover:bg-accent/50"
        >
          {heading}
        </button>
        {open && body}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div>{heading}</div>
      {body}
    </div>
  );
}
