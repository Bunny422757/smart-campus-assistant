import * as Dialog from "@radix-ui/react-dialog";
import { ExternalLink, FileText, X } from "lucide-react";
import type { ReactNode } from "react";
import { CATEGORY_NAMES } from "@/types/chat";
import type { SourceDocument } from "@/types/chat";
import { pdfUrl } from "@/services/chatService";

export function DocumentDialog({ open, onOpenChange, title, description, children }: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: string;
  children: ReactNode;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-60 bg-black/50" />
        <Dialog.Content className="fixed inset-y-0 right-0 z-70 flex w-full max-w-lg flex-col border-l border-border bg-background shadow-2xl">
          <div className="flex items-start justify-between gap-4 border-b border-border p-5 sm:p-7">
            <div>
              <Dialog.Title className="text-xl font-semibold text-foreground">{title}</Dialog.Title>
              <Dialog.Description className="mt-1 text-sm text-foreground-muted">{description}</Dialog.Description>
            </div>
            <Dialog.Close className="rounded-lg p-2 text-foreground-muted hover:bg-surface-hover" aria-label="Close panel">
              <X className="size-5" />
            </Dialog.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-5 sm:p-7">{children}</div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function SourceCard({ source, number }: { source: SourceDocument; number: number }) {
  const details = [
    source.category && (CATEGORY_NAMES[source.category] ?? source.category),
    source.page && `PDF page ${source.page}`,
    source.heading,
    source.academic_year,
    source.regulation,
  ].filter(Boolean);
  return (
    <article className="mb-4 rounded-2xl border border-border bg-card p-4">
      <div className="flex items-center gap-2 text-sm font-semibold text-foreground">
        <FileText className="size-4 shrink-0 text-primary" />
        <span className="break-all">{number}. {source.filename || source.source || "Source document"}</span>
      </div>
      <p className="mt-1 text-xs text-foreground-muted">{details.join(" · ")}</p>
      {source.subject && <p className="mt-2 text-sm font-medium">{source.subject}</p>}
      {source.excerpt && <blockquote className="mt-3 whitespace-pre-line border-l-2 border-primary/30 pl-3 text-sm leading-6 text-foreground-secondary">{source.excerpt}</blockquote>}
      <div className="flex flex-wrap gap-x-4">
        {source.document_id && (!source.source_url || (source.page && import.meta.env.MODE !== "pages-campus"))
          && <PdfLink id={source.document_id} page={source.page} filename={source.filename} />}
        <OfficialLink url={source.source_url} />
      </div>
    </article>
  );
}

export function PdfLink({ id, page, filename }: { id: string; page?: number; filename?: string }) {
  return (
    <a className="mt-3 inline-flex items-center gap-2 text-sm font-medium text-primary hover:underline"
      href={pdfUrl(id, page, filename)} target="_blank" rel="noopener noreferrer">
      Open PDF <ExternalLink className="size-3.5" />
    </a>
  );
}

export function OfficialLink({ url }: { url?: string }) {
  if (!url) return null;
  const link = URL.canParse(url) ? new URL(url) : null;
  if (!link || link.protocol !== "https:" || link.username || link.password
      || link.port || !["griet.ac.in", "www.griet.ac.in"].includes(link.hostname)) return null;
  return (
    <a className="mt-3 inline-flex items-center gap-2 text-sm font-medium text-primary hover:underline"
      href={link.href} target="_blank" rel="noopener noreferrer">
      {link.pathname.toLowerCase().endsWith(".pdf") ? "Open official PDF" : "Official source"} <ExternalLink className="size-3.5" />
    </a>
  );
}
