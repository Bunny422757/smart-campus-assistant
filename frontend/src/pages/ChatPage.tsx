import AppLayout from "@/components/layout/AppLayout";
import ChatMessages from "@/components/chat/ChatMessages";
import ChatInput from "@/components/chat/ChatInput";
import CategoryPills from "@/components/chat/CategoryPills";
import WelcomeHero from "@/components/chat/WelcomeHero";
import { useChat } from "@/hooks/useChat";

/**
 * Main chat page — the single page of the application.
 * Premium AI chatbot layout with category pills, messages, and floating input.
 */
export default function ChatPage() {
  const {
    messages,
    isLoading,
    isBusy,
    regenerate,
    stop,
    selectedCategory,
    setSelectedCategory,
    sendMessage,
  } = useChat();

  const isWelcome = messages.length === 0 && !isLoading;
  const composer = (
    <ChatInput
      onSendMessage={sendMessage}
      disabled={isBusy}
      onStop={isBusy ? stop : undefined}
      embedded={isWelcome}
    />
  );

  return (
    <AppLayout>
      <div className="campus-workspace flex h-full flex-col">
        {import.meta.env.SCA_PAGES_LOCAL_REVIEW === "1" && (
          <p role="note" className="border-b border-border bg-card px-4 py-2 text-sm text-foreground sm:px-8">
            Local review. This campus corpus is awaiting public redistribution approval.
          </p>
        )}
        {import.meta.env.VITE_SYNTHETIC_DEMO === "1" && (
          <p role="note" className="border-b border-border bg-card px-4 py-2 text-sm text-foreground sm:px-8">
            Synthetic demo. All documents and answers are fictional examples. Consult official GRIET sources for academic information.
            {import.meta.env.VITE_BROWSER_DEMO === "1" && " Search runs on your device. The first question downloads the model."}
          </p>
        )}
        <div className="border-b border-border px-4 py-2 sm:px-8 lg:hidden">
          <div className="mx-auto max-w-7xl">
            <CategoryPills
              selected={selectedCategory}
              onChange={setSelectedCategory}
            />
          </div>
        </div>

        {isWelcome ? (
          <div className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto">
            <WelcomeHero composer={composer} onSuggestionClick={sendMessage} disabled={isBusy} />
          </div>
        ) : (
          <>
            <ChatMessages
              messages={messages}
              isLoading={isLoading}
              onRegenerate={isBusy ? undefined : regenerate}
            />
            {composer}
          </>
        )}
      </div>
    </AppLayout>
  );
}
