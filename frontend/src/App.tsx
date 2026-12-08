import { lazy, Suspense } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import { ErrorBoundary } from "@/components/common/ErrorBoundary";
import { ThemeProvider } from "@/contexts/ThemeContext";
import { ChatProvider } from "@/contexts/ChatContext";
import { TooltipProvider } from "@/components/ui/tooltip";

// Lazy-load pages for code splitting
const ChatPage = lazy(() => import("@/pages/ChatPage"));

// React Query client with sensible defaults
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 2,
      staleTime: 30_000,
    },
    mutations: {
      retry: 1,
    },
  },
});

/** Loading fallback while ChatPage chunk loads */
function PageLoader() {
  return (
    <div className="flex items-center justify-center min-h-screen bg-background">
      <div className="flex flex-col items-center gap-4">
        <div className="w-12 h-12 rounded-[var(--radius-xl)] bg-primary/10 flex items-center justify-center">
          <div className="h-5 w-5 animate-spin rounded-full border-2 border-primary border-t-transparent" />
        </div>
        <p className="text-sm text-foreground-muted font-medium">Loading...</p>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <ThemeProvider>
        <ChatProvider>
          <QueryClientProvider client={queryClient}>
            <TooltipProvider>
              <BrowserRouter>
                <Suspense fallback={<PageLoader />}>
                  <Routes>
                    <Route path="/" element={<ChatPage />} />
                    {/* Future routes can be added here */}
                    <Route path="*" element={<ChatPage />} />
                  </Routes>
                </Suspense>
              </BrowserRouter>
              <Toaster
                position="top-right"
                richColors
                closeButton
                toastOptions={{
                  duration: 4000,
                  className: "!rounded-[var(--radius-md)] !shadow-lg",
                }}
              />
            </TooltipProvider>
          </QueryClientProvider>
        </ChatProvider>
      </ThemeProvider>
    </ErrorBoundary>
  );
}
