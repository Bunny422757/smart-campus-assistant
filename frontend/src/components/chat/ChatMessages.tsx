import React, { useEffect, useRef } from "react";
import { AnimatePresence } from "framer-motion";
import type { ChatMessage as ChatMessageType } from "@/types/chat";
import ChatMessage from "./ChatMessage";
import TypingIndicator from "./TypingIndicator";

interface ChatMessagesProps {
  messages: ChatMessageType[];
  isLoading: boolean;
  onRegenerate?: () => void;
}

const ChatMessages = React.memo(function ChatMessages({
  messages,
  isLoading,
  onRegenerate,
}: ChatMessagesProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <div className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto">
      <div className="mx-auto min-h-full w-full pb-6 pt-3 sm:pt-6">
        <AnimatePresence mode="popLayout">
          {messages.map((message, index) => (
            <ChatMessage key={message.id} message={message}
              onRegenerate={index === messages.length - 1 ? onRegenerate : undefined} />
          ))}
        </AnimatePresence>

        <AnimatePresence>{isLoading && <TypingIndicator />}</AnimatePresence>

        <div ref={bottomRef} className="h-1" />
      </div>
    </div>
  );
});

export default ChatMessages;
