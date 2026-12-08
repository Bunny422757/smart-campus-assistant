import { useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { sendChatMessage } from "@/services/chatService";
import { useChatContext } from "@/contexts/ChatContext";
import type { CategoryValue, ChatMessage } from "@/types/chat";
import { generateId } from "@/lib/utils";
import { userFacingErrorMessage } from "@/api/apiError";

export function useChat() {
  const { activeConversation, activeConversationId, selectedCategory, setSelectedCategory, startTurn, finishTurn } = useChatContext();
  const messages = activeConversation?.messages ?? [];
  const pending = useRef<AbortController | null>(null);
  const [pendingConversation, setPendingConversation] = useState<string | null>(null);
  const mutation = useMutation({
    mutationFn: sendChatMessage,
    // An interrupted request may still be running on the server.
    retry: false,
  });

  function categoryValue(value: string): CategoryValue | undefined {
    if (value === "Placements" || value === "Syllabus" || value === "Regulations") return value;
  }

  async function run(id: string, question: ChatMessage, history: ChatMessage[], replaceId?: string) {
    const controller = new AbortController();
    pending.current = controller;
    setPendingConversation(id);
    try {
      const data = await mutation.mutateAsync({
        message: question.content,
        category: question.category,
        history: history.filter((message) => message.role === "user").slice(-6).map((message) => message.content),
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        finishTurn(id, {
          id: replaceId ?? generateId(), role: "assistant", content: data.response, sources: data.sources,
          category: data.category, timestamp: new Date(),
        }, replaceId);
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        finishTurn(id, {
          id: replaceId ?? generateId(), role: "assistant", content: userFacingErrorMessage(error), timestamp: new Date(),
        }, replaceId);
      }
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setPendingConversation(null);
      }
    }
  }

  function sendMessage(content: string) {
    if (pending.current) return;
    const question = { id: generateId(), role: "user", content, timestamp: new Date(), category: categoryValue(selectedCategory) } as const;
    void run(startTurn(question), question, messages);
  }

  function regenerate() {
    if (pending.current || !activeConversationId) return;
    const last = messages.at(-1);
    const offset = messages.findLastIndex((message) => message.role === "user");
    if (last?.role !== "assistant" || offset < 0) return;
    void run(activeConversationId, messages[offset], messages.slice(0, offset), last.id);
  }

  function stop() {
    pending.current?.abort();
    pending.current = null;
    setPendingConversation(null);
  }

  return {
    messages, selectedCategory, setSelectedCategory, sendMessage, regenerate, stop,
    isBusy: pendingConversation !== null,
    isLoading: pendingConversation !== null && pendingConversation === activeConversationId,
  };
}
