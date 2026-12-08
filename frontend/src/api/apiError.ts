import axios, { type AxiosError, type AxiosResponse } from "axios";

type ErrorEnvelope = {
  error?: {
    code?: unknown;
    request_id?: unknown;
  };
};

type ApiErrorKind = "server" | "timeout" | "network" | "client";

const SAFE_MESSAGES: Record<string, string> = {
  invalid_content_length: "The request could not be read. Please try again.",
  request_body_too_large: "This request is too large. Shorten it and try again.",
  validation_error: "Some request details are invalid. Review them and try again.",
  authentication_unavailable: "Authentication is temporarily unavailable. Try again later.",
  authentication_required: "Authentication is required. Sign in and try again.",
  invalid_identity: "Authentication is required. Sign in and try again.",
  permission_denied: "You do not have permission to perform this action.",
  chat_capacity_exhausted: "The assistant is busy. Wait a moment and try again.",
  chat_admission_timeout: "The assistant is busy. Wait a moment and try again.",
  chat_shutting_down: "The assistant is temporarily unavailable. Try again shortly.",
  runtime_not_ready: "The assistant is starting or temporarily unavailable. Try again shortly.",
  provider_rate_limited: "The answer service is busy. Please try again later.",
  provider_timeout: "The answer service took too long to respond. You can try again.",
  provider_unavailable: "The answer service is temporarily unavailable. Try again later.",
  provider_request_failed: "The answer could not be generated. Please try again.",
  provider_not_configured: "Chat is temporarily unavailable. Please contact support.",
  pdf_message_limit_exceeded: "This export contains too many messages to create as a PDF.",
  pdf_total_text_limit_exceeded: "This export is too large. Export a shorter conversation.",
  database_unavailable: "The requested campus data is temporarily unavailable.",
  database_clear_disabled: "Database maintenance is unavailable through this service.",
  database_rebuild_disabled: "Database maintenance is unavailable through this service.",
  not_found: "The requested resource could not be found.",
  method_not_allowed: "This action is not supported.",
  request_failed: "The request could not be completed. Please try again.",
  internal_server_error: "Something went wrong on our side. Please try again later.",
};

const STATUS_MESSAGES: Record<number, string> = {
  400: "The request could not be read. Please check it and try again.",
  401: "Authentication is required. Sign in and try again.",
  403: "You do not have permission to perform this action.",
  413: "This request is too large. Shorten it and try again.",
  422: "Some request details are invalid. Review them and try again.",
  429: "The answer service is busy. Please try again later.",
  500: "Something went wrong on our side. Please try again later.",
  502: "The answer service could not complete the request. Please try again.",
  503: "The service is temporarily busy or unavailable. Try again shortly.",
  504: "The answer service took too long to respond. You can try again.",
};

const SAFE_REQUEST_ID = /^[A-Za-z0-9_-]{8,80}$/;

export class ApiError extends Error {
  readonly status?: number;
  readonly code: string;
  readonly requestId?: string;
  readonly kind: ApiErrorKind;

  constructor(
    message: string,
    options: { status?: number; code: string; requestId?: string; kind: ApiErrorKind },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.code = options.code;
    this.requestId = options.requestId;
    this.kind = options.kind;
  }
}

function safeRequestId(value: unknown): string | undefined {
  return typeof value === "string" && SAFE_REQUEST_ID.test(value) ? value : undefined;
}

function responseHeader(response: AxiosResponse | undefined, name: string): unknown {
  const headers = response?.headers as unknown as Record<string, unknown> | undefined;
  if (!headers) return undefined;
  const getter = headers.get;
  if (typeof getter === "function") {
    return (getter as (this: unknown, header: string) => unknown).call(headers, name);
  }
  return headers[name.toLowerCase()] ?? headers[name];
}

async function parseErrorEnvelope(data: unknown): Promise<ErrorEnvelope | undefined> {
  if (typeof Blob !== "undefined" && data instanceof Blob) {
    if (data.size > 16_384) return undefined;
    data = await data.text();
  }
  if (typeof data === "string") {
    if (data.length > 16_384) return undefined;
    try {
      data = JSON.parse(data) as unknown;
    } catch {
      return undefined;
    }
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) return undefined;
  const error = (data as ErrorEnvelope).error;
  if (!error || typeof error !== "object" || Array.isArray(error)) return undefined;
  return { error };
}

function statusMessage(status: number): string {
  return STATUS_MESSAGES[status] ?? "The request could not be completed. Please try again.";
}

export async function normalizeApiError(value: unknown): Promise<ApiError> {
  if (!axios.isAxiosError(value)) {
    return new ApiError("The request could not be completed. Please try again.", {
      code: "request_failed",
      kind: "client",
    });
  }

  const error = value as AxiosError<unknown>;
  const response = error.response;
  if (response) {
    const envelope = await parseErrorEnvelope(response.data).catch(() => undefined);
    const candidateCode = envelope?.error?.code;
    const code = typeof candidateCode === "string" && Object.hasOwn(SAFE_MESSAGES, candidateCode)
      ? candidateCode
      : `http_${response.status}`;
    const message = SAFE_MESSAGES[code] ?? statusMessage(response.status);
    const requestId = safeRequestId(responseHeader(response, "x-request-id"))
      ?? safeRequestId(envelope?.error?.request_id);
    return new ApiError(message, { status: response.status, code, requestId, kind: "server" });
  }

  if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
    return new ApiError(
      "The request timed out. It may still be processing; check the conversation before sending again.",
      {
      code: "client_timeout",
      kind: "timeout",
      },
    );
  }
  if (error.request || error.code === "ERR_NETWORK") {
    return new ApiError(
      "The connection was interrupted. The request may have completed; check the conversation before resending.",
      {
      code: "network_unavailable",
      kind: "network",
      },
    );
  }
  return new ApiError("The request could not be prepared. Please try again.", {
    code: "request_failed",
    kind: "client",
  });
}

export function userFacingErrorMessage(error: unknown): string {
  const safeError = error instanceof ApiError
    ? error
    : new ApiError("The request could not be completed. Please try again.", {
        code: "request_failed",
        kind: "client",
      });
  return safeError.requestId
    ? `${safeError.message} (Reference: ${safeError.requestId})`
    : safeError.message;
}
