import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Send, Loader2, MessagesSquare, Sparkles, RotateCcw, AlertCircle } from "lucide-react";
import ReactMarkdown from "react-markdown";
import { api } from "@/lib/api";
import { useChatStore } from "@/stores/chat-store";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ChatMessage } from "@/lib/types";

const SUGGESTIONS = [
  "What is diabetic retinopathy?",
  "Explain the difference between mild and moderate DR.",
  "What lifestyle changes help slow DR progression?",
  "How is proliferative DR treated?",
];

function uid() {
  return Math.random().toString(36).slice(2, 11);
}

export function useChatSend() {
  const add = useChatStore((s) => s.add);
  const update = useChatStore((s) => s.update);
  const setThinking = useChatStore((s) => s.setThinking);

  return useMutation({
    mutationFn: async (message: string) => {
      const userMsg: ChatMessage = {
        id: uid(),
        role: "user",
        content: message,
        createdAt: Date.now(),
        status: "ok",
      };
      const assistantId = uid();
      add(userMsg);
      add({
        id: assistantId,
        role: "assistant",
        content: "",
        createdAt: Date.now(),
        status: "sending",
      });
      setThinking(true);
      try {
        const res = await api.query(message);
        update(assistantId, { content: res.answer, status: "ok" });
        return res;
      } catch (e) {
        update(assistantId, {
          content: (e as Error).message || "Failed to get a response.",
          status: "error",
        });
        throw e;
      } finally {
        setThinking(false);
      }
    },
  });
}

export function ChatPanel({ className }: { className?: string }) {
  const messages = useChatStore((s) => s.messages);
  const isThinking = useChatStore((s) => s.isThinking);
  const [input, setInput] = useState("");
  const send = useChatSend();
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, isThinking]);

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const msg = input.trim();
    if (!msg || send.isPending) return;
    setInput("");
    send.mutate(msg);
  };

  return (
    <div className={cn("glass-strong flex flex-col h-full overflow-hidden", className)}>
      <div className="flex items-center justify-between px-5 py-4 border-b border-white/10">
        <div className="flex items-center gap-2">
          <div className="grid place-items-center h-8 w-8 rounded-lg bg-primary/15 ring-1 ring-primary/30">
            <MessagesSquare className="h-4 w-4 text-primary" />
          </div>
          <div>
            <div className="text-sm font-semibold">Clinical Assistant</div>
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
              RAG-powered DR explanation engine
            </div>
          </div>
        </div>
        <span className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
          <span className="h-1.5 w-1.5 rounded-full bg-primary animate-pulse" />
          Live
        </span>
      </div>

      <div ref={scrollRef} className="flex-1 overflow-y-auto scrollbar-thin px-5 py-5 space-y-4">
        {messages.length === 0 ? (
          <div className="space-y-4">
            <div className="glass p-4 text-sm text-muted-foreground">
              <p className="text-foreground font-medium mb-1">Hello — I'm your DR assistant.</p>
              Upload a fundus image for an automatic stage explanation, or ask any
              diabetic-retinopathy question directly.
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-2 flex items-center gap-1.5">
                <Sparkles className="h-3 w-3" /> Suggested
              </p>
              <div className="grid gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => send.mutate(s)}
                    className="text-left text-sm glass px-3 py-2 hover:bg-white/10 transition"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((m) => <MessageBubble key={m.id} message={m} onRetry={() => send.mutate(messages.find((x) => x.role === "user" && x.createdAt < m.createdAt)?.content ?? "")} />)
        )}
        {isThinking && (
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
            Thinking…
          </div>
        )}
      </div>

      <form onSubmit={onSubmit} className="border-t border-white/10 p-3">
        <div className="flex items-center gap-2 glass px-3 py-2 rounded-2xl">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                onSubmit(e);
              }
            }}
            rows={1}
            placeholder="Ask about diagnosis, precautions, progression…"
            className="flex-1 bg-transparent resize-none outline-none text-sm leading-5 placeholder:text-muted-foreground min-h-[20px] max-h-24 py-0.5"
            aria-label="Message the clinical assistant"
          />
          <Button type="submit" size="icon" variant="glow" disabled={!input.trim() || send.isPending}>
            {send.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          </Button>
        </div>
        <p className="text-[10px] text-muted-foreground mt-2 px-1">
          this not a medical diagnosis, consult a medical professional for further clarification
        </p>
      </form>
    </div>
  );
}

function MessageBubble({ message, onRetry }: { message: ChatMessage; onRetry: () => void }) {
  const isUser = message.role === "user";
  return (
    <div className={cn("flex", isUser ? "justify-end" : "justify-start")}>
      <div
        className={cn(
          "max-w-[85%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed",
          isUser
            ? "bg-primary/15 text-foreground ring-1 ring-primary/25 rounded-br-sm"
            : "glass rounded-bl-sm",
        )}
      >
        {message.status === "sending" && !message.content ? (
          <div className="flex gap-1.5 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce" />
            <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce [animation-delay:120ms]" />
            <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce [animation-delay:240ms]" />
          </div>
        ) : message.status === "error" ? (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-destructive text-xs">
              <AlertCircle className="h-3.5 w-3.5" />
              {message.content}
            </div>
            <Button variant="glass" size="sm" onClick={onRetry}>
              <RotateCcw className="h-3 w-3" /> Retry
            </Button>
          </div>
        ) : isUser ? (
          <p className="whitespace-pre-wrap">{message.content}</p>
        ) : (
          <div className="prose prose-sm prose-invert max-w-none [&_p]:my-1.5 [&_ul]:my-1.5 [&_strong]:text-foreground">
            <ReactMarkdown>{message.content}</ReactMarkdown>
          </div>
        )}
      </div>
    </div>
  );
}
