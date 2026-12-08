import React, { useCallback, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { DocumentDialog, SourceCard } from "./DocumentDialog";
import { motion } from "framer-motion";
import { Bot, Check, Copy, RefreshCw, User } from "lucide-react";
import { toast } from "sonner";
import type { ChatMessage as ChatMessageType } from "@/types/chat";

interface ChatMessageProps {
  message: ChatMessageType;
  onRegenerate?: () => void;
}

const ChatMessage = React.memo(function ChatMessage({
  message,
  onRegenerate,
}: ChatMessageProps) {
  const isUser = message.role === "user";
  const [copied, setCopied] = useState(false);
  const [sourceNumber, setSourceNumber] = useState<number | null>(null);

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      toast.success("Copied to clipboard");
      setTimeout(() => setCopied(false), 2000);
    } catch {
      toast.error("Failed to copy");
    }
  }, [message.content]);

  const timestamp = new Date(message.timestamp).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });

  const sources = message.sources ?? [];
  const markdown = message.content.replace(/(?<!\\)\[(\d+)\]/g, (match, value: string) =>
    sources[Number(value) - 1] ? `[${value}](#citation-${value})` : match,
  );

  if (isUser) {
    return (
      <motion.article
        id={`msg-${message.id}`}
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.28 }}
        className="mx-auto flex w-full max-w-5xl justify-end px-4 py-3 md:px-8"
        aria-label="Your message"
      >
        <div className="flex max-w-[86%] items-end gap-3 md:max-w-[72%]">
          <div>
            <div className="rounded-[20px] rounded-br-lg bg-user-bubble px-5 py-3.5 text-user-bubble-text shadow-lg shadow-primary/18">
              <p className="whitespace-pre-wrap text-sm leading-7 md:text-base">
                {message.content}
              </p>
            </div>
            <p className="mt-1.5 pr-1 text-right text-xs text-foreground-muted">
              {timestamp}
            </p>
          </div>
          <div className="mb-6 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-primary/20 bg-primary/15">
            <User className="h-4 w-4 text-primary" />
          </div>
        </div>
      </motion.article>
    );
  }

  return (
    <motion.article
      id={`msg-${message.id}`}
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="mx-auto flex w-full max-w-5xl justify-start px-4 py-3 md:px-8"
      aria-label="Assistant message"
    >
      <div className="flex w-full min-w-0 items-start gap-3 md:max-w-[92%]">
        <div className="mt-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl border border-primary/20 bg-primary/15">
          <Bot className="h-5 w-5 text-primary" />
        </div>

        <div className="min-w-0 flex-1">
          <div className="rounded-[20px] rounded-tl-lg border border-border bg-assistant-bubble px-5 py-4 text-assistant-bubble-text shadow-sm">
            <div className="markdown-content text-sm leading-7 md:text-base">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                disallowedElements={["img"]}
                components={{
                  a: ({ href, children }) => {
                    const match = href?.match(/^#citation-(\d+)$/);
                    const number = match ? Number(match[1]) : 0;
                    if (!sources[number - 1]) return <span>{children}</span>;
                    return <button type="button" className="campus-citation mx-0.5 inline-flex rounded-md bg-primary-light px-2 text-xs font-semibold text-primary"
                      aria-label={`Open source ${number}`} onClick={() => setSourceNumber(number)}>{number}</button>;
                  },
                  table: ({ children }) => <div className="overflow-x-auto"><table>{children}</table></div>,
                }}
              >{markdown}</ReactMarkdown>
            </div>
          </div>

          <div className="ml-1 mt-2 flex items-center gap-1.5">
            <span className="mr-2 text-xs text-foreground-muted">{timestamp}</span>

            <button
              onClick={handleCopy}
              className="rounded-lg p-1.5 text-foreground-muted transition-all duration-200 hover:bg-surface-hover hover:text-foreground"
              aria-label="Copy message"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-success" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>

            {onRegenerate && (
              <button
                onClick={onRegenerate}
                className="rounded-lg p-1.5 text-foreground-muted transition-all duration-200 hover:bg-surface-hover hover:text-foreground"
                aria-label="Regenerate response"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            )}
            {sources.length > 0 && <button type="button" onClick={() => setSourceNumber(0)}
              className="rounded-lg px-2 py-1 text-xs font-semibold text-primary hover:bg-primary-light">
              {sources.length} {sources.length === 1 ? "source" : "sources"}
            </button>}
          </div>
        </div>
      </div>
      <DocumentDialog open={sourceNumber !== null} onOpenChange={(open) => { if (!open) setSourceNumber(null); }}
        title="Supporting sources" description="Inspect the PDF passages used in this answer.">
        {sources.map((source, index) => (sourceNumber === 0 || sourceNumber === index + 1)
          ? <SourceCard key={source.chunk_id ?? index} source={source} number={index + 1} /> : null)}
      </DocumentDialog>
    </motion.article>
  );
});

export default ChatMessage;

