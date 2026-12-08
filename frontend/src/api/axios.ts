import axios from "axios";
import { normalizeApiError } from "./apiError";

const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
  timeout: 30_000,
  headers: {
    "Content-Type": "application/json",
  },
});

// ── Request interceptor ──
apiClient.interceptors.request.use(
  (config) => {
    // Future: attach auth tokens here
    return config;
  },
  async (error: unknown) => {
    throw await normalizeApiError(error);
  },
);

// ── Response interceptor ──
apiClient.interceptors.response.use(
  (response) => response,
  async (error: unknown) => {
    throw await normalizeApiError(error);
  },
);

export default apiClient;
