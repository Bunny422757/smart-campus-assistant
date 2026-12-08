import React, { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { ArrowUp, Square } from "lucide-react";

interface ChatInputProps {
  onSendMessage: (message: string) => void;
  disabled?: boolean;
  placeholder?: string;
  onStop?: () => void;
  embedded?: boolean;
}

const ChatInput = React.memo(function ChatInput({
  onSendMessage,
  disabled = false,
  placeholder = "Ask a campus question…",
  onStop,
  embedded = false,
}: ChatInputProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [value]);

  const handleSubmit = useCallback(() => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSendMessage(trimmed);
    setValue("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
    setTimeout(() => textareaRef.current?.focus(), 0);
  }, [disabled, onSendMessage, value]);

  const handleKeyDown = useCallback(
    (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
        event.preventDefault();
        handleSubmit();
      }
    },
    [handleSubmit]
  );

  const canSend = value.trim().length > 0 && !disabled;

  return (
    <div className={embedded ? "" : "campus-composer-dock px-4 pb-4 pt-2 sm:px-8 sm:pb-5"}>
      <div className="mx-auto max-w-[56rem]">
        <div className="campus-composer flex items-end gap-2 rounded-2xl border border-border bg-card p-1.5 sm:p-2">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={(event) => setValue(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            disabled={disabled}
            maxLength={4000}
            rows={1}
            className="max-h-[180px] min-h-[50px] min-w-0 flex-1 resize-none bg-transparent px-3 py-3 text-base leading-[26px] text-foreground placeholder:text-foreground-muted focus:outline-none disabled:cursor-not-allowed disabled:opacity-50 sm:px-4"
            aria-label="Message input"
            autoComplete="off"
          />

          <motion.button
            type="button"
            onClick={onStop ?? handleSubmit}
            disabled={!canSend && !onStop}
            whileHover={canSend ? { scale: 1.05 } : {}}
            whileTap={canSend ? { scale: 0.94 } : {}}
            className={`mb-1 mr-0.5 flex size-10 shrink-0 items-center justify-center rounded-xl transition-colors ${
              canSend || onStop
                ? "campus-action text-primary-foreground"
                : "bg-muted text-foreground-muted"
            }`}
            aria-label={onStop ? "Stop waiting for response" : "Send message"}
          >
            {onStop ? <Square className="size-4 fill-current" /> : <ArrowUp className="size-5" />}
          </motion.button>
        </div>

        {!embedded && <p className="mt-2 hidden text-center text-xs text-foreground-muted sm:block">
          <kbd>Enter</kbd> to send <span className="px-1" aria-hidden="true">·</span> <kbd>Shift + Enter</kbd> for a new line
        </p>}
      </div>
    </div>
  );
});

export default ChatInput;
