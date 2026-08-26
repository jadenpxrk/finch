import {
  Button,
  Skeleton,
  Textarea,
  sx,
} from "@base-design-system/react";
import {
  Chip,
  ChipRow,
  MessageBubble,
  MutedText,
  ScreenState,
} from "@base-design-system/react/screen-layout";
import * as stylex from "@stylexjs/stylex";
import { useQuery } from "@tanstack/react-query";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";

import { fetchSuggestions, streamAsk } from "../api/client";
import type { AskDisposition, SlotRef } from "../api/types";

type MessageStatus = "pending" | "streaming" | "done" | "error";

type ChatMessage = {
  id: string;
  question: string;
  sources: SlotRef[] | null;
  text: string;
  disposition: AskDisposition | null;
  status: MessageStatus;
};

const enter = stylex.keyframes({
  from: { opacity: 0, transform: "translateY(6px)" },
  to: { opacity: 1, transform: "translateY(0)" },
});

const styles = stylex.create({
  root: {
    display: "flex",
    minHeight: 0,
    flex: "1 1 0%",
    flexDirection: "column",
  },
  transcript: {
    display: "flex",
    minHeight: 0,
    flex: "1 1 0%",
    flexDirection: "column",
    overflow: "auto",
    paddingInline: "1.25rem",
    paddingBlock: "0.75rem",
  },
  thread: {
    display: "flex",
    width: "100%",
    maxWidth: "40rem",
    marginInline: "auto",
    flexDirection: "column",
    gap: "0.75rem",
    flex: "1 1 auto",
  },
  turn: {
    display: "grid",
    gap: "0.75rem",
  },
  empty: {
    display: "flex",
    flex: "1 1 auto",
    alignItems: "center",
    justifyContent: "center",
    paddingBlock: "2rem",
  },
  enter: {
    animationName: enter,
    animationDuration: "150ms",
    animationTimingFunction: "cubic-bezier(0.16, 1, 0.3, 1)",
    animationFillMode: "both",
    ["@media (prefers-reduced-motion: reduce)"]: {
      animationName: null,
      animationDuration: "0s",
    },
  },
  answer: {
    margin: 0,
    whiteSpace: "pre-wrap",
    fontSize: "0.875rem",
    lineHeight: 1.625,
    color: "var(--foreground)",
  },
  composer: {
    width: "100%",
    maxWidth: "40rem",
    marginInline: "auto",
    display: "grid",
    gap: "0.5rem",
    paddingInline: "1.25rem",
    paddingBlock: "0.75rem",
    paddingBottom: "1.25rem",
  },
  field: {
    display: "flex",
    alignItems: "stretch",
    gap: "0.5rem",
  },
  composerField: {
    flex: "1 1 auto",
    minWidth: 0,
    width: "auto",
  },
  send: {
    height: "auto",
    flexShrink: 0,
    alignSelf: "stretch",
  },
  chipSkeleton: {
    height: "1.5rem",
    width: "6.5rem",
    borderRadius: "0.375rem",
    ["@media (prefers-reduced-motion: reduce)"]: { animationName: null, animationDuration: "0s" },
  },
  sourceSkeleton: {
    height: "1.5rem",
    width: "6.5rem",
    borderRadius: "var(--radius)",
    ["@media (prefers-reduced-motion: reduce)"]: { animationName: null, animationDuration: "0s" },
  },
  lineSkeleton: {
    height: "0.75rem",
    width: "70%",
    borderRadius: "0.375rem",
    ["@media (prefers-reduced-motion: reduce)"]: { animationName: null, animationDuration: "0s" },
  },
  lineSkeletonShort: {
    height: "0.75rem",
    width: "42%",
    borderRadius: "0.375rem",
    ["@media (prefers-reduced-motion: reduce)"]: { animationName: null, animationDuration: "0s" },
  },
  sourceLabel: {
    margin: 0,
    fontSize: "0.75rem",
    lineHeight: "1rem",
    fontWeight: "500",
    color: "var(--muted-foreground)",
  },
  waiting: {
    display: "grid",
    gap: "0.5rem",
  },
});

function newId(): string {
  return crypto.randomUUID();
}

function sourceLabel(slot: SlotRef): string {
  return `${slot.subject} · ${slot.predicate}`;
}

export function AskScreen() {
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const pinToBottom = useRef(true);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const pendingTokens = useRef("");
  const frameRef = useRef<number | null>(null);
  const activeIdRef = useRef<string | null>(null);

  const suggestions = useQuery({
    queryKey: ["suggestions"],
    queryFn: fetchSuggestions,
  });

  const flushTokens = useCallback(() => {
    frameRef.current = null;
    const chunk = pendingTokens.current;
    pendingTokens.current = "";
    const id = activeIdRef.current;
    if (!chunk || !id) return;
    setMessages((current) =>
      current.map((message) =>
        message.id === id ? { ...message, text: message.text + chunk } : message,
      ),
    );
  }, []);

  const pushToken = useCallback(
    (textChunk: string) => {
      pendingTokens.current += textChunk;
      if (frameRef.current == null) {
        frameRef.current = requestAnimationFrame(flushTokens);
      }
    },
    [flushTokens],
  );

  const flushNow = useCallback(() => {
    if (frameRef.current != null) {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    }
    flushTokens();
  }, [flushTokens]);

  useLayoutEffect(() => {
    const el = scrollerRef.current;
    if (el && pinToBottom.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (frameRef.current != null) cancelAnimationFrame(frameRef.current);
    };
  }, []);

  const ask = useCallback(
    async (question: string) => {
      const trimmed = question.trim();
      if (!trimmed) return;

      abortRef.current?.abort();
      flushNow();

      const id = newId();
      activeIdRef.current = id;
      pinToBottom.current = true;
      setDraft("");
      setMessages((current) => [
        ...current,
        {
          id,
          question: trimmed,
          sources: null,
          text: "",
          disposition: null,
          status: "pending",
        },
      ]);

      const abort = new AbortController();
      abortRef.current = abort;

      try {
        for await (const event of streamAsk({ question: trimmed }, abort.signal)) {
          if (event.event === "sources") {
            setMessages((current) =>
              current.map((message) =>
                message.id === id
                  ? { ...message, sources: event.data.slots, status: "streaming" }
                  : message,
              ),
            );
          } else if (event.event === "token") {
            pushToken(event.data.text);
          } else if (event.event === "done") {
            flushNow();
            setMessages((current) =>
              current.map((message) =>
                message.id === id
                  ? {
                      ...message,
                      disposition: event.data.disposition,
                      text: event.data.disposition === "refuse" ? "" : event.data.answer,
                      status: "done",
                    }
                  : message,
              ),
            );
          }
        }
      } catch (error) {
        if (abort.signal.aborted) {
          flushNow();
          setMessages((current) =>
            current.map((message) =>
              message.id === id && message.status !== "done" ? { ...message, status: "done" } : message,
            ),
          );
          return;
        }
        flushNow();
        setMessages((current) =>
          current.map((message) =>
            message.id === id
              ? {
                  ...message,
                  status: "error",
                  text: error instanceof Error ? error.message : "Couldn't reach memory.",
                }
              : message,
          ),
        );
      }
    },
    [flushNow, pushToken],
  );

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(draft);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void ask(draft);
    }
  }

  const suggestionList = suggestions.data?.suggestions.slice(0, 3) ?? [];
  const busy = messages.some((message) => message.status === "pending" || message.status === "streaming");

  return (
    <div {...sx(styles.root)}>
      <div
        ref={scrollerRef}
        {...sx(styles.transcript)}
        onScroll={(event) => {
          const el = event.currentTarget;
          pinToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight <= 72;
        }}
      >
        <div {...sx(styles.thread)}>
          {messages.length === 0 ? (
            <div {...sx(styles.empty)}>
              <ScreenState
                title="Ask your memory"
                description="Sources show up first. Answers stream from what Finch already believes."
              />
            </div>
          ) : (
            messages.map((message) => (
              <article key={message.id} {...sx(styles.enter)}>
                <div {...sx(styles.turn)}>
                  <MessageBubble align="end">{message.question}</MessageBubble>
                  <MessageBubble align="start">
                    <AssistantBody message={message} />
                  </MessageBubble>
                </div>
              </article>
            ))
          )}
        </div>
      </div>

      <form {...sx(styles.composer)} onSubmit={onSubmit}>
        {suggestions.isLoading ? (
          <ChipRow>
            <Skeleton sx={styles.chipSkeleton} />
            <Skeleton sx={styles.chipSkeleton} />
            <Skeleton sx={styles.chipSkeleton} />
          </ChipRow>
        ) : suggestionList.length > 0 ? (
          <ChipRow>
            {suggestionList.map((item) => (
              <Button
                key={item}
                type="button"
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => void ask(item)}
              >
                {item}
              </Button>
            ))}
          </ChipRow>
        ) : null}
        <div {...sx(styles.field)}>
          <Textarea
            sx={styles.composerField}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask something you never typed into a search box"
            rows={2}
            size="sm"
            aria-label="Question"
          />
          <Button type="submit" disabled={busy || draft.trim().length === 0} sx={styles.send}>
            Ask
          </Button>
        </div>
      </form>
    </div>
  );
}

function AssistantBody({ message }: { message: ChatMessage }) {
  if (message.status === "error") {
    return <MutedText>{message.text || "Couldn't reach memory."}</MutedText>;
  }

  if (message.disposition === "refuse") {
    return (
      <ScreenState
        title="I haven't seen anything about that yet"
        description="Nothing in memory matches this. Try a question about something already stored."
      />
    );
  }

  const waitingForSources = message.sources === null;
  const waitingForText =
    (message.status === "pending" || message.status === "streaming") && message.text.length === 0;

  return (
    <div {...sx(styles.waiting)}>
      {waitingForSources ? (
        <ChipRow>
          <Skeleton sx={styles.sourceSkeleton} />
          <Skeleton sx={styles.sourceSkeleton} />
        </ChipRow>
      ) : message.sources && message.sources.length > 0 ? (
        <div {...sx(styles.waiting)}>
          <p {...sx(styles.sourceLabel)}>Sources</p>
          <ChipRow>
            {message.sources.map((slot) => (
              <Chip key={slot.slot_id}>{sourceLabel(slot)}</Chip>
            ))}
          </ChipRow>
        </div>
      ) : null}
      {message.text ? (
        <p {...sx(styles.answer)}>{message.text}</p>
      ) : waitingForText && !waitingForSources ? (
        <>
          <Skeleton sx={styles.lineSkeleton} />
          <Skeleton sx={styles.lineSkeletonShort} />
        </>
      ) : null}
    </div>
  );
}
