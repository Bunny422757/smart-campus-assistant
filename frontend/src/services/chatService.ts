import apiClient from "../api/axios";
import type {
  ChatRequest,
  ChatResponse,
  TimetableFiltersResponse,
  ChatMessage,
  LibraryDocument,
} from "../types/chat";

/**
 * Send a chat message to the backend.
 *
 * The backend validates message, category, section, and semester fields.
 */
export async function sendChatMessage(
  { signal, ...request }: ChatRequest & { signal?: AbortSignal },
): Promise<ChatResponse> {
  // Exceed the backend's configured 60-second provider timeout so the client
  // does not abandon a request while the provider is still within its limit.
  // This is not a guarantee of server-side cancellation or idempotency.
  const { data } = await apiClient.post<ChatResponse>("/chat", request, { timeout: 75_000, signal });
  return data;
}

export async function getDocuments(signal?: AbortSignal): Promise<LibraryDocument[]> {
  const { data } = await apiClient.get<LibraryDocument[]>("/documents", { signal });
  return data;
}

export function pdfUrl(documentId: string, page?: number) {
  const base = (apiClient.defaults.baseURL ?? "").replace(/\/$/, "");
  return `${base}/documents/${encodeURIComponent(documentId)}/pdf${page ? `#page=${page}` : ""}`;
}

/**
 * Fetch available timetable filter options (sections & semesters).
 *
 */
export async function getTimetableFilters(): Promise<TimetableFiltersResponse> {
  const { data } = await apiClient.get<TimetableFiltersResponse>(
    "/metadata/timetable-filters",
  );
  return data;
}

/**
 * Clear the vector database.
 *
 * Requires the administrator X-Admin-Key header; it is not intended for the
 * normal student-facing frontend.
 */
export async function clearDatabase(): Promise<{ message: string }> {
  const { data } = await apiClient.post<{ message: string }>("/db/clear");
  return data;
}

/**
 * Clear and rebuild the vector database.
 *
 * Requires the administrator X-Admin-Key header; it is not intended for the
 * normal student-facing frontend.
 */
export async function rebuildDatabase(): Promise<{ message: string }> {
  const { data } = await apiClient.post<{ message: string }>("/db/rebuild");
  return data;
}

/**
 * Export chat history to PDF.
 *
 */
export async function exportChatPdf(
  history: ChatMessage[],
): Promise<Blob> {
  const { data } = await apiClient.post(
    "/export/pdf",
    {
      messages: history.map((m) => ({
        role: m.role,
        content: m.content,
      })),
    },
    { responseType: "blob" },
  );
  return data;
}
