import React from "react";
import { AlertTriangle } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ErrorBoundaryState {
  hasError: boolean;
}

/**
 * Global error boundary that catches React rendering errors
 * and displays a friendly fallback UI instead of a white screen.
 */
export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(_error: Error): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(_error: Error, info: React.ErrorInfo) {
    console.error("[SCA] UI render failure", {
      event: "ui.render_failure",
      componentStackAvailable: Boolean(info.componentStack),
    });
  }

  render() {
    if (this.state.hasError) {
      return (
        <div role="alert" className="flex flex-col items-center justify-center min-h-screen px-4 text-center bg-background">
          <AlertTriangle className="h-16 w-16 text-warning mb-4" />
          <h1 className="text-2xl font-bold text-foreground mb-2">
            Something went wrong
          </h1>
          <p className="text-muted mb-6 max-w-md">
            The interface encountered an unexpected problem. Reload the page to try again.
          </p>
          <Button
            onClick={() => {
              this.setState({ hasError: false });
              window.location.reload();
            }}
          >
            Reload Application
          </Button>
        </div>
      );
    }

    return this.props.children;
  }
}
