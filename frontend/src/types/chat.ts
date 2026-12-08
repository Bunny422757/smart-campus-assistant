/** Represents a single chat message in the conversation. */
export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: Date;
  sources?: SourceDocument[];
  category?: CategoryValue;
}

/** Represents a full conversation with metadata. */
export interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: Date;
  category: string;
}

export type CategoryValue = "Syllabus" | "Regulations" | "Placements";
export const ALL_CATEGORIES = ["All", "Placements", "Syllabus", "Regulations"] as const;

export const CATEGORY_NAMES: Record<string, string> = {
  All: "All Documents",
  Placements: "Placements",
  Syllabus: "Syllabus",
  Regulations: "Academic Regulations",
};

export interface ChatRequest {
  message: string;
  category?: CategoryValue;
  history?: string[];
}

export interface SourceDocument {
  source?: string;
  source_url?: string;
  page?: number;
  document_id?: string;
  chunk_id?: string;
  filename?: string;
  category?: string;
  heading?: string;
  regulation?: string;
  academic_year?: string;
  semester?: number;
  subject?: string;
  excerpt?: string;
}

export interface ChatResponse {
  response: string;
  category?: CategoryValue;
  sources: SourceDocument[];
}

export interface LibraryDocument {
  id: string;
  filename: string;
  source?: string;
  category: string | null;
  categories?: string[];
  status: string;
  pages: number;
  chunk_count: number;
  warnings: string[];
  source_url?: string;
  format?: "pdf" | "json";
}

/** Response from the /metadata/timetable-filters endpoint. */
export interface TimetableFiltersResponse {
  sections: string[];
  semesters: string[];
}

/** Sidebar info card data structure. */
export interface InfoCardData {
  title: string;
  items?: string[];
  description?: string;
}

/** Suggestion card data for the welcome screen. */
export interface SuggestionItem {
  icon: string;
  title: string;
  query: string;
}

