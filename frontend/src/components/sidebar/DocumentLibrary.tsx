import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { DocumentDialog, OfficialLink, PdfLink } from "@/components/chat/DocumentDialog";
import { getDocuments } from "@/services/chatService";
import { CATEGORY_NAMES, type LibraryDocument } from "@/types/chat";

const STATUS: Record<string, string> = {
  indexed: "Indexed", out_of_scope: "Outside current scope", failed: "Failed",
  duplicate: "Duplicate", unsupported_format: "Unsupported format", deferred: "Deferred",
};

function categories(item: LibraryDocument) {
  return (item.categories ?? (item.category ? [item.category] : []))
    .map((category) => CATEGORY_NAMES[category] ?? category);
}

export function DocumentLibrary({ open, onOpenChange }: { open: boolean; onOpenChange: (value: boolean) => void }) {
  const [search, setSearch] = useState("");
  const library = useQuery({
    queryKey: ["campus-documents"], queryFn: ({ signal }) => getDocuments(signal),
    enabled: open, retry: false,
  });
  const documents = library.data?.filter((item) =>
    `${item.filename} ${item.source ?? ""} ${categories(item).join(" ")} ${STATUS[item.status] ?? item.status}`
      .toLowerCase().includes(search.trim().toLowerCase()),
  ) ?? [];
  return (
    <DocumentDialog open={open} onOpenChange={onOpenChange} title="Document library"
      description="Browse campus files and their indexing status.">
      <input className="mb-5 w-full rounded-xl border border-border bg-card px-4 py-2.5 text-sm"
        aria-label="Search documents" placeholder="Search filename, category, or status" value={search}
        onChange={(event) => setSearch(event.target.value)} />
      {library.isPending && <p role="status">Loading the document inventory…</p>}
      {library.isError && <div role="alert">
        <p>The document library is unavailable.</p>
        <button type="button" className="mt-2 text-sm font-medium text-primary" onClick={() => void library.refetch()}>Try again</button>
      </div>}
      {library.isSuccess && documents.length === 0 && <p>No matching documents.</p>}
      <ul className="space-y-3">
        {documents.map((item) => <li key={item.id} className="rounded-xl border border-border bg-card p-4">
          <p className="break-all text-sm font-semibold">{item.filename}</p>
          <p className="mt-1 text-xs text-foreground-muted">
            {[categories(item).join(", "), STATUS[item.status] ?? item.status,
              item.pages > 0 && `${item.pages} PDF pages`, item.chunk_count > 0 && `${item.chunk_count} indexed sections`]
              .filter(Boolean).join(" · ")}
          </p>
          {item.warnings.map((warning) => <p key={warning} className="mt-2 text-xs text-foreground-muted">{warning}</p>)}
          {item.status === "indexed" && <div className="flex flex-wrap gap-x-4">
            {item.format !== "json" && <PdfLink id={item.id} />}
            <OfficialLink url={item.source_url} />
          </div>}
        </li>)}
      </ul>
    </DocumentDialog>
  );
}
