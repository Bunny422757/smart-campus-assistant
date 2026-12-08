import React, { useMemo, useCallback } from "react";
import { X } from "lucide-react";
import type { Conversation } from "@/types/chat";

interface ChatHistoryProps {
  conversations: Conversation[];
  activeConversationId: string | null;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
}

/** Format a timestamp to "10:24 AM" or "Yesterday" etc. */
function formatTime(date: Date): string {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const yesterday = new Date(today.getTime() - 86400000);
  const d = new Date(date);

  if (d >= today) {
    return d.toLocaleTimeString("en-US", {
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
    });
  }
  if (d >= yesterday) {
    return "Yesterday";
  }
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

/** Group conversations by relative date. */
function groupByDate(conversations: Conversation[]) {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const yesterday = new Date(today.getTime() - 86400000);
  const weekAgo = new Date(today.getTime() - 7 * 86400000);

  const groups: { label: string; items: Conversation[] }[] = [
    { label: "Today", items: [] },
    { label: "Yesterday", items: [] },
    { label: "Previous 7 Days", items: [] },
    { label: "Older", items: [] },
  ];

  for (const conv of conversations) {
    const created = new Date(conv.createdAt);
    if (created >= today) {
      groups[0].items.push(conv);
    } else if (created >= yesterday) {
      groups[1].items.push(conv);
    } else if (created >= weekAgo) {
      groups[2].items.push(conv);
    } else {
      groups[3].items.push(conv);
    }
  }

  return groups.filter((g) => g.items.length > 0);
}

/**
 * Sidebar chat history — grouped by date with timestamps and
 * small circle bullet indicators matching the target design.
 */
const ChatHistory = React.memo(function ChatHistory({
  conversations,
  activeConversationId,
  onSelectConversation,
  onDeleteConversation,
}: ChatHistoryProps) {
  const groups = useMemo(() => groupByDate(conversations), [conversations]);

  const handleDelete = useCallback(
    (e: React.MouseEvent, id: string) => {
      e.stopPropagation();
      onDeleteConversation(id);
    },
    [onDeleteConversation]
  );

  if (conversations.length === 0) {
    return (
      <div>
        <p className="text-xs text-foreground-muted px-2 py-4 text-center">
          No conversations yet
        </p>
      </div>
    );
  }

  return (
    <div>
      <div className="space-y-3">
        {groups.map((group) => (
          <div key={group.label}>
            <p className="text-[10px] font-medium text-foreground-muted uppercase tracking-wider px-2 mb-1">
              {group.label}
            </p>
            <div className="space-y-0.5">
              {group.items.map((conv) => {
                const isActive = conv.id === activeConversationId;
                return (
                  <button
                    key={conv.id}
                    onClick={() => onSelectConversation(conv.id)}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-[var(--radius-md)] text-left transition-colors duration-150 group cursor-pointer ${
                      isActive
                        ? "bg-sidebar-active text-primary"
                        : "text-foreground-secondary hover:bg-sidebar-hover hover:text-foreground"
                    }`}
                    aria-current={isActive ? "page" : undefined}
                    aria-label={`Chat: ${conv.title}`}
                  >
                    {/* Circle bullet indicator */}
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        isActive ? "bg-primary" : "bg-foreground-muted/40"
                      }`}
                    />
                    <span className="min-w-0 flex-1 truncate text-sm">
                      {conv.title || "New Chat"}
                    </span>
                    {/* Timestamp */}
                    <span className="text-[10px] text-foreground-muted shrink-0 group-hover:hidden">
                      {formatTime(conv.createdAt)}
                    </span>
                    {/* Delete button on hover */}
                    <span
                      onClick={(e) => handleDelete(e, conv.id)}
                      className="hidden group-hover:flex p-0.5 rounded hover:bg-destructive/10 hover:text-destructive transition-all shrink-0"
                      role="button"
                      aria-label={`Delete chat: ${conv.title}`}
                    >
                      <X className="w-3 h-3" />
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
});

export default ChatHistory;
