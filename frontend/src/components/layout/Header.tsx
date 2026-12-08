import React from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronRight, LibraryBig, Menu } from "lucide-react";
import { Button } from "@/components/ui/button";
import ThemeToggle from "@/components/common/ThemeToggle";
import Sidebar from "./Sidebar";
import { useChatContext } from "@/contexts/ChatContext";
import { CATEGORY_NAMES } from "@/types/chat";

const Header = React.memo(function Header() {
  const { sidebarOpen, toggleSidebar, closeSidebar, selectedCategory } = useChatContext();

  return (
    <>
      <header className="campus-header relative z-30 flex h-15 shrink-0 items-center justify-between gap-3 border-b border-border px-4 sm:px-8 lg:px-12">
        <div className="flex min-w-0 items-center gap-3">
          <Button
            variant="ghost"
            size="icon"
            onClick={toggleSidebar}
            className="size-9 shrink-0 rounded-xl border border-border bg-card lg:hidden"
            aria-label={sidebarOpen ? "Close menu" : "Open menu"}
          >
            <Menu className="h-5 w-5" />
          </Button>

          <span className="campus-crest size-8 shrink-0 lg:hidden" aria-hidden="true" />
          <span className="truncate text-sm font-semibold tracking-tight text-foreground lg:hidden">GRIET Campus Assistant</span>
          <div aria-label="Document scope" className="hidden min-w-0 items-center gap-2.5 text-sm lg:flex">
            <LibraryBig className="size-4 shrink-0 text-primary" aria-hidden="true" />
            <span className="text-foreground-muted">Campus documents</span>
            <ChevronRight className="size-3.5 text-foreground-muted" aria-hidden="true" />
            <span className="truncate font-semibold text-foreground">{CATEGORY_NAMES[selectedCategory] ?? CATEGORY_NAMES.All}</span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <ThemeToggle className="size-9 rounded-xl border border-border bg-card" />
        </div>
      </header>

      <AnimatePresence>
        {sidebarOpen && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
              className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm lg:hidden"
              onClick={closeSidebar}
              aria-hidden="true"
            />

            <motion.div
              initial={{ x: -300 }}
              animate={{ x: 0 }}
              exit={{ x: -300 }}
              transition={{ type: "spring", damping: 28, stiffness: 320 }}
              className="fixed inset-y-0 left-0 z-50 w-[280px] max-w-[88vw] lg:hidden"
            >
              <Sidebar />
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </>
  );
});

export default Header;

