import React from "react";
import { motion } from "framer-motion";
import { Bot } from "lucide-react";

const TypingIndicator = React.memo(function TypingIndicator() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: 0.25 }}
      className="mx-auto flex w-full max-w-5xl gap-3 px-4 py-4 md:px-8"
    >
      <div className="mt-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl border border-primary/20 bg-primary/15">
        <Bot className="h-5 w-5 text-primary" />
      </div>

      <div className="flex items-center gap-3 rounded-[20px] rounded-tl-lg border border-border bg-assistant-bubble px-5 py-4 shadow-sm">
        <div className="flex items-center gap-1.5">
          <span className="typing-dot h-2 w-2 rounded-full bg-primary/70" />
          <span className="typing-dot h-2 w-2 rounded-full bg-primary/70" />
          <span className="typing-dot h-2 w-2 rounded-full bg-primary/70" />
        </div>
        <span role="status" className="text-sm text-foreground-muted">Searching campus documents…</span>
      </div>
    </motion.div>
  );
});

export default TypingIndicator;

