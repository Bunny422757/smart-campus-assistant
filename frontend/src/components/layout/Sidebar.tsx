import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { BookOpen, GraduationCap, Library, MessageSquarePlus, PanelLeft, PanelLeftClose, Search, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import ChatHistory from "@/components/sidebar/ChatHistory";
import { useChatContext } from "@/contexts/ChatContext";

import { CATEGORY_NAMES } from "@/types/chat";

const SIDEBAR_CATEGORIES = [
  { label: "All", icon: Library },
  { label: "Placements", icon: GraduationCap },
  { label: "Syllabus", icon: BookOpen },
  { label: "Regulations", icon: ShieldCheck },
];

const Sidebar = React.memo(function Sidebar() {
  const {
    conversations,
    activeConversationId,
    sidebarCollapsed,
    newChat,
    closeSidebar,
    switchConversation,
    deleteConversation,
    toggleSidebarCollapse,
    selectedCategory,
    setSelectedCategory,
  } = useChatContext();

  const [searchQuery, setSearchQuery] = useState("");

  const filteredConversations = useMemo(() => {
    if (!searchQuery.trim()) return conversations;
    const lower = searchQuery.toLowerCase();
    return conversations.filter(
      (conversation) =>
        conversation.title.toLowerCase().includes(lower) ||
        conversation.messages.some((message) =>
          message.content.toLowerCase().includes(lower)
        )
    );
  }, [conversations, searchQuery]);

  if (sidebarCollapsed) {
    return (
      <motion.aside
        initial={{ width: 280 }}
        animate={{ width: 76 }}
        transition={{ duration: 0.3, ease: "easeInOut" }}
        className="campus-sidebar flex h-dvh shrink-0 flex-col items-center gap-3 border-r border-sidebar-border py-4"
        aria-label="Collapsed sidebar"
      >
        <span className="campus-crest size-10" aria-label="GRIET" role="img" />

        <Button
          onClick={newChat}
          size="icon"
          className="campus-action size-10 rounded-xl"
          aria-label="New chat"
        >
          <MessageSquarePlus className="h-5 w-5" />
        </Button>

        <div className="flex-1" />

        <Button
          variant="ghost"
          size="icon"
          onClick={toggleSidebarCollapse}
          className="h-10 w-10 rounded-xl border border-border bg-surface/50"
          aria-label="Expand sidebar"
        >
          <PanelLeft className="h-5 w-5" />
        </Button>
      </motion.aside>
    );
  }

  return (
    <motion.aside
      initial={{ x: -20, opacity: 0 }}
      animate={{ x: 0, opacity: 1, width: 280 }}
      transition={{ duration: 0.3, ease: "easeOut" }}
      className="campus-sidebar flex h-dvh w-[280px] max-w-full shrink-0 flex-col overflow-hidden border-r border-sidebar-border"
      aria-label="Sidebar"
    >
      <div className="space-y-5 p-4 sm:p-5">
        <div className="flex items-center gap-3">
          <span className="campus-crest size-11 shrink-0" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <h2 className="campus-wordmark text-lg font-bold leading-tight text-primary">GRIET</h2>
            <p className="text-xs font-medium text-foreground-muted">Smart Campus Assistant</p>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={toggleSidebarCollapse}
            className="hidden h-9 w-9 rounded-xl text-foreground-muted hover:text-foreground xl:inline-flex"
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose className="h-4 w-4" />
          </Button>
        </div>

        <Button
          onClick={newChat}
          className="campus-action h-10 w-full justify-center rounded-xl text-sm font-semibold text-primary-foreground"
        >
          <MessageSquarePlus className="h-5 w-5" />
          New Chat
        </Button>

      </div>

      <div className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto px-4">
        <div className="space-y-6 pb-5">
          <section>
            <h3 className="mb-2 px-2 text-xs font-semibold text-foreground-muted">
              Knowledge sources
            </h3>
            <div className="space-y-1">
              {SIDEBAR_CATEGORIES.map(({ label, icon: Icon }) => {
                const isActive = selectedCategory === label;
                return (
                  <button
                    key={label}
                    onClick={() => { setSelectedCategory(label); closeSidebar(); }}
                    className={`campus-nav-item flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors ${
                      isActive
                        ? "bg-sidebar-active text-primary"
                        : "text-foreground-secondary hover:bg-sidebar-hover hover:text-foreground"
                    }`}
                    aria-pressed={isActive}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="truncate font-medium">{CATEGORY_NAMES[label]}</span>
                  </button>
                );
              })}
            </div>
          </section>
          <section className="border-t border-border pt-5">
            <h3 className="mb-2 px-2 text-xs font-semibold text-foreground-muted">Conversations</h3>
            <div className="relative mb-2">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-foreground-muted" />
              <Input
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
                aria-label="Search conversations"
                placeholder="Search conversations…"
                className="h-9 rounded-xl border-border bg-background/50 pl-9 text-xs"
              />
            </div>
            <ChatHistory
              conversations={filteredConversations}
              activeConversationId={activeConversationId}
              onSelectConversation={switchConversation}
              onDeleteConversation={deleteConversation}
            />
          </section>
        </div>
      </div>

    </motion.aside>
  );
});

export default Sidebar;

