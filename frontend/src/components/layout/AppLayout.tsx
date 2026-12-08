import React from "react";
import Sidebar from "./Sidebar";
import Header from "./Header";

interface AppLayoutProps {
  children: React.ReactNode;
}

/**
 * Main application layout — two-panel design.
 * Desktop: fixed sidebar (280px) + main content area.
 * Tablet: collapsible sidebar.
 * Mobile: drawer navigation via Header.
 */
const AppLayout = React.memo(function AppLayout({ children }: AppLayoutProps) {
  return (
    <div className="flex h-dvh overflow-hidden bg-background text-foreground">
      <div className="hidden lg:block">
        <Sidebar />
      </div>

      <div className="flex-1 flex flex-col min-w-0 overflow-hidden bg-background/80">
        <Header />
        <main className="flex-1 overflow-hidden">{children}</main>
      </div>
    </div>
  );
});

export default AppLayout;
