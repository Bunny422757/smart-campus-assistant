import React, {
  createContext,
  useContext,
  useState,
  useCallback,
  useEffect,
} from "react";
import type { ChatMessage, Conversation } from "@/types/chat";
import { generateId } from "@/lib/utils";

interface ChatContextValue {
  /** All stored conversations */
  conversations: Conversation[];
  /** Currently active conversation (or null if none) */
  activeConversation: Conversation | null;
  /** ID of the active conversation */
  activeConversationId: string | null;
  /** Whether the sidebar is expanded */
  sidebarOpen: boolean;
  /** Whether the sidebar is collapsed to icon rail (desktop) */
  sidebarCollapsed: boolean;
  /** Start a new chat */
  newChat: () => void;
  /** Switch to a specific conversation */
  switchConversation: (id: string) => void;
  /** Delete a conversation */
  deleteConversation: (id: string) => void;
  /** Clear all conversations */
  clearAll: () => void;
  startTurn: (message: ChatMessage) => string;
  finishTurn: (conversationId: string, message: ChatMessage, replaceId?: string) => void;
  /** Search conversations by query */
  searchConversations: (query: string) => Conversation[];
  /** Toggle mobile sidebar */
  toggleSidebar: () => void;
  /** Close mobile sidebar */
  closeSidebar: () => void;
  /** Toggle sidebar collapse (desktop icon rail) */
  toggleSidebarCollapse: () => void;
  /** Selected category */
  selectedCategory: string;
  /** Set selected category */
  setSelectedCategory: (category: string) => void;
}

const ChatContext = createContext<ChatContextValue | undefined>(undefined);

const storagePrefix = import.meta.env.MODE === "pages-campus" ? "sca-campus-pages"
  : import.meta.env.VITE_BROWSER_DEMO === "1" ? "sca-pages" : "sca";
const STORAGE_KEY = `${storagePrefix}-conversations`;
const ACTIVE_KEY = `${storagePrefix}-active-conversation`;
const COLLAPSED_KEY = "sca-sidebar-collapsed";

function loadConversations(): Conversation[] {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (!stored) return [];
    const parsed = JSON.parse(stored);
    return parsed.map((c: Conversation) => ({
      ...c,
      createdAt: new Date(c.createdAt),
      messages: c.messages.map((m: ChatMessage) => ({
        ...m,
        timestamp: new Date(m.timestamp),
      })),
    }));
  } catch {
    return [];
  }
}

function saveConversations(conversations: Conversation[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
  } catch {
    // Storage full or unavailable
  }
}

export function ChatProvider({ children }: { children: React.ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[]>(loadConversations);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(
    () => localStorage.getItem(ACTIVE_KEY)
  );
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => localStorage.getItem(COLLAPSED_KEY) === "true"
  );
  const [selectedCategory, setSelectedCategory] = useState("All");

  // Persist conversations
  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  // Persist active conversation ID
  useEffect(() => {
    if (activeConversationId) {
      localStorage.setItem(ACTIVE_KEY, activeConversationId);
    } else {
      localStorage.removeItem(ACTIVE_KEY);
    }
  }, [activeConversationId]);

  // Persist sidebar collapsed state
  useEffect(() => {
    localStorage.setItem(COLLAPSED_KEY, String(sidebarCollapsed));
  }, [sidebarCollapsed]);

  const activeConversation = conversations.find(
    (c) => c.id === activeConversationId
  ) ?? null;

  const newChat = useCallback(() => {
    const conversation: Conversation = {
      id: generateId(),
      title: "New Chat",
      messages: [],
      createdAt: new Date(),
      category: "All",
    };
    setConversations((prev) => [conversation, ...prev]);
    setActiveConversationId(conversation.id);
    setSelectedCategory("All");
    setSidebarOpen(false);
  }, []);

  const switchConversation = useCallback((id: string) => {
    setActiveConversationId(id);
    const category = conversations.find((conversation) => conversation.id === id)?.category;
    setSelectedCategory(["Syllabus", "Placements", "Regulations"].includes(category ?? "") ? category! : "All");
    setSidebarOpen(false);
  }, [conversations]);

  const deleteConversation = useCallback(
    (id: string) => {
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
      }
    },
    [activeConversationId]
  );

  const clearAll = useCallback(() => {
    setConversations([]);
    setActiveConversationId(null);
  }, []);

  const startTurn = useCallback(
    (message: ChatMessage) => {
      if (!activeConversationId) {
        const conversation: Conversation = {
          id: generateId(),
          title: message.content.slice(0, 50),
          messages: [message],
          createdAt: new Date(),
          category: selectedCategory,
        };
        setConversations((prev) => [conversation, ...prev]);
        setActiveConversationId(conversation.id);
        return conversation.id;
      }

      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== activeConversationId) return c;
          const updatedMessages = [...c.messages, message];
          // Update title from the first user message
          const title =
            c.messages.length === 0 && message.role === "user"
              ? message.content.slice(0, 50)
              : c.title;
          return { ...c, messages: updatedMessages, title, category: selectedCategory };
        })
      );
      return activeConversationId;
    },
    [activeConversationId, selectedCategory]
  );

  const finishTurn = useCallback((id: string, message: ChatMessage, replaceId?: string) => {
    setConversations((previous) => previous.map((conversation) => {
      if (conversation.id !== id) return conversation;
      const messages = replaceId
        ? conversation.messages.map((item) => item.id === replaceId ? message : item)
        : [...conversation.messages, message];
      return { ...conversation, messages };
    }));
  }, []);

  const searchConversations = useCallback(
    (query: string): Conversation[] => {
      if (!query.trim()) return conversations;
      const lower = query.toLowerCase();
      return conversations.filter(
        (c) =>
          c.title.toLowerCase().includes(lower) ||
          c.messages.some((m) => m.content.toLowerCase().includes(lower))
      );
    },
    [conversations]
  );

  const toggleSidebar = useCallback(() => {
    setSidebarOpen((prev) => !prev);
  }, []);

  const closeSidebar = useCallback(() => {
    setSidebarOpen(false);
  }, []);

  const toggleSidebarCollapse = useCallback(() => {
    setSidebarCollapsed((prev) => !prev);
  }, []);

  return (
    <ChatContext.Provider
      value={{
        conversations,
        activeConversation,
        activeConversationId,
        sidebarOpen,
        sidebarCollapsed,
        newChat,
        switchConversation,
        deleteConversation,
        clearAll,
        startTurn,
        finishTurn,
        searchConversations,
        toggleSidebar,
        closeSidebar,
        toggleSidebarCollapse,
        selectedCategory,
        setSelectedCategory,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
}

export function useChatContext(): ChatContextValue {
  const context = useContext(ChatContext);
  if (!context) {
    throw new Error("useChatContext must be used within a ChatProvider");
  }
  return context;
}
