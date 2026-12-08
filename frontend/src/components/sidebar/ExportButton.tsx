import React, { useCallback, useState } from "react";
import { FileDown, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Conversation } from "@/types/chat";
import { toast } from "sonner";
import { userFacingErrorMessage } from "@/api/apiError";

interface ExportButtonProps {
  conversations: Conversation[];
}

/**
 * Export all chat conversations to a text file.
 * Restyled to match the premium sidebar design.
 */
const ExportButton = React.memo(function ExportButton({
  conversations,
}: ExportButtonProps) {
  const [exporting, setExporting] = useState(false);

  const handleExport = useCallback(async () => {
    const allMessages = conversations.flatMap((c) => c.messages);
    if (allMessages.length === 0) {
      toast.warning("No chat history to export!");
      return;
    }

    setExporting(true);
    try {
      let textContent = "";
      for (const conv of conversations) {
        if (conv.messages.length === 0) continue;
        textContent += `\n${"═".repeat(50)}\n`;
        textContent += `📝 ${conv.title}\n`;
        textContent += `📅 ${new Date(conv.createdAt).toLocaleString()}\n`;
        textContent += `${"═".repeat(50)}\n\n`;

        for (const m of conv.messages) {
          textContent += `${m.role === "user" ? "👤 YOU" : "🤖 ASSISTANT"}:\n${m.content}\n\n---\n\n`;
        }
      }

      const header = `GRIET Smart Campus Assistant — Chat Export\nExported: ${new Date().toLocaleString()}\n${"═".repeat(50)}\n`;
      const blob = new Blob([header + textContent], {
        type: "text/plain;charset=utf-8",
      });
      const url = URL.createObjectURL(blob);
      const filename = `griet_chat_export_${new Date().toISOString().slice(0, 10)}.txt`;
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      toast.success("Chat exported successfully!");
    } catch (error) {
      toast.error(userFacingErrorMessage(error));
    } finally {
      setExporting(false);
    }
  }, [conversations]);

  return (
    <Button
      variant="ghost"
      size="sm"
      className="w-full justify-start gap-2 text-foreground-secondary h-9"
      onClick={handleExport}
      disabled={exporting}
      aria-label="Export chat history"
    >
      {exporting ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
      ) : (
        <FileDown className="h-3.5 w-3.5" />
      )}
      <span className="text-xs">Export Chats</span>
    </Button>
  );
});

export default ExportButton;
