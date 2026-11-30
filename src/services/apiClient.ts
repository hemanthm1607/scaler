import { translate } from '../i18n/translations.ts';
import type {
  DifficultyLevel,
  ExplanationLength,
  PageId,
  ResponseFormat,
  ServerStatusResponse,
  SubjectId,
  TeachingStyle,
  TtsApiResponse,
  TutorApiResponse,
  TutorModeContext,
  TutorPersonality,
} from '../types/tutor.ts';

export type ApiErrorKind =
  | 'html-response'
  | 'malformed-json'
  | 'empty-response'
  | 'http-error'
  | 'network'
  | 'timeout'
  | 'aborted';

export class ApiClientError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;
  readonly code?: string;
  readonly canRetry: boolean;
  readonly suggestDemoMode: boolean;
  readonly retryAfterSeconds?: number;

  constructor(params: {
    message: string;
    kind: ApiErrorKind;
    status?: number;
    code?: string;
    canRetry?: boolean;
    suggestDemoMode?: boolean;
    retryAfterSeconds?: number;
  }) {
    super(params.message);
    this.name = 'ApiClientError';
    this.kind = params.kind;
    this.status = params.status;
    this.code = params.code;
    this.canRetry = params.canRetry ?? true;
    this.suggestDemoMode = params.suggestDemoMode ?? false;
    this.retryAfterSeconds = params.retryAfterSeconds;
  }
}

export interface RequestJsonOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'DELETE';
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  interfaceLanguage?: string;
  fetchFn?: typeof fetch;
  baseUrl?: string;
  /** Maximum automatic retries for transient 503/504/network errors (never retries permanent 4xx). */
  maxRetries?: number;
  /** Base backoff delay in ms for exponential backoff with jitter. */
  retryBaseDelayMs?: number;
  /** Coalesce identical concurrent in-flight requests (default: true). */
  deduplicate?: boolean;
  /** Respect active per-endpoint 429 cooldown window before calling network. */
  respectCooldown?: boolean;
}

export interface TutorRequestPayload {
  message: string;
  explanationLanguage: string;
  learningLanguage: string | null;
  subject: SubjectId;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
  personality: TutorPersonality;
  teachingStyle: TeachingStyle;
  explanationLength: ExplanationLength;
  difficulty: DifficultyLevel;
  responseFormat: ResponseFormat;
  modeContext: TutorModeContext;
  sessionFocus?: string;
  preferredMode?: 'live' | 'demo';
}

export interface VoiceInterpretRequestPayload {
  transcript: string;
  currentPage: PageId;
  interfaceLanguage: string;
  explanationLanguage: string;
  hasActiveConversation: boolean;
  isReadingPage?: boolean;
}

export interface VoiceInterpretResponse {
  available: boolean;
  intent:
    | {
        kind:
          | 'read_page'
          | 'stop_reading'
          | 'pause_reading'
          | 'resume_reading'
          | 'report_progress'
          | 'navigate'
          | 'set_explanation_language'
          | 'set_interface_language'
          | 'set_tutor_voice_language'
          | 'simpler_explanation'
          | 'repeat_last'
          | 'ask_tutor'
          | 'unknown';
        confidence: number;
        page?: PageId;
        languageCode?: string;
        prompt?: string;
      }
    | null;
  cached?: boolean;
}

interface InFlightEntry {
  promise: Promise<unknown>;
  controller: AbortController;
  waiters: number;
}

const inFlightRequests = new Map<string, InFlightEntry>();
const endpointCooldownUntil = new Map<string, number>();

export function resetApiClientState(): void {
  for (const entry of inFlightRequests.values()) {
    entry.controller.abort();
  }
  inFlightRequests.clear();
  endpointCooldownUntil.clear();
}

export function getEndpointCooldownRemainingSeconds(endpoint: string): number {
  const normalized = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  const until = endpointCooldownUntil.get(normalized);
  if (!until) return 0;
  const diff = until - Date.now();
  if (diff <= 0) {
    endpointCooldownUntil.delete(normalized);
    return 0;
  }
  return Math.ceil(diff / 1000);
}

function parseRetryAfterSeconds(headerValue: string | null): number | undefined {
  if (!headerValue) return undefined;
  const trimmed = headerValue.trim();
  if (!trimmed) return undefined;

  const numeric = Number(trimmed);
  if (Number.isFinite(numeric) && numeric > 0) {
    return Math.min(120, Math.ceil(numeric));
  }

  const parsedDate = Date.parse(trimmed);
  if (Number.isFinite(parsedDate)) {
    const deltaSec = Math.ceil((parsedDate - Date.now()) / 1000);
    if (deltaSec > 0) {
      return Math.min(120, deltaSec);
    }
  }
  return undefined;
}

function getDefaultBaseUrl(): string {
  try {
    const metaEnv = (import.meta as { env?: Record<string, string | undefined> }).env;
    const configured = metaEnv?.VITE_API_BASE_URL?.trim() ?? '';
    return configured.replace(/\/+$/, '');
  } catch {
    return '';
  }
}

function isDevEnvironment(): boolean {
  try {
    const metaEnv = (import.meta as { env?: Record<string, unknown> }).env;
    return Boolean(metaEnv?.DEV);
  } catch {
    return false;
  }
}

function looksLikeHtml(text: string, contentType: string): boolean {
  const ct = contentType.toLowerCase();
  if (ct.includes('text/html') || ct.includes('application/xhtml+xml')) {
    return true;
  }
  const trimmed = text.trimStart().toLowerCase();
  return (
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<head') ||
    trimmed.startsWith('<body')
  );
}

function mapHttpErrorMessage(
  status: number,
  serverMessage: string | undefined,
  interfaceLanguage: string,
  retryAfterSeconds?: number
): { message: string; suggestDemoMode: boolean; canRetry: boolean } {
  const isEnglish = !interfaceLanguage || interfaceLanguage.startsWith('en');
  if (status === 400) {
    return {
      message: isEnglish && serverMessage ? serverMessage : translate(interfaceLanguage, 'errors.badRequest'),
      suggestDemoMode: false,
      canRetry: false,
    };
  }
  if (status === 401 || status === 403) {
    return {
      message: isEnglish && serverMessage ? serverMessage : translate(interfaceLanguage, 'errors.badRequest'),
      suggestDemoMode: false,
      canRetry: false,
    };
  }
  if (status === 404) {
    return {
      message: translate(interfaceLanguage, 'errors.notFound'),
      suggestDemoMode: true,
      canRetry: true,
    };
  }
  if (status === 413) {
    return {
      message: translate(interfaceLanguage, 'errors.payloadTooLarge'),
      suggestDemoMode: false,
      canRetry: false,
    };
  }
  if (status === 429) {
    const baseMsg =
      isEnglish && serverMessage ? serverMessage : translate(interfaceLanguage, 'errors.rateLimited');
    const waitHint =
      retryAfterSeconds && isEnglish && !/\d+\s*second/i.test(baseMsg)
        ? ` Please wait about ${retryAfterSeconds} second${retryAfterSeconds === 1 ? '' : 's'} before retrying.`
        : '';
    return {
      message: `${baseMsg}${waitHint}`.trim(),
      suggestDemoMode: true,
      canRetry: true,
    };
  }
  if (status === 502 || status === 503) {
    return {
      message: isEnglish && serverMessage ? serverMessage : translate(interfaceLanguage, 'errors.upstreamUnavailable'),
      suggestDemoMode: true,
      canRetry: true,
    };
  }
  if (status === 504) {
    return {
      message: translate(interfaceLanguage, 'errors.timeout'),
      suggestDemoMode: true,
      canRetry: true,
    };
  }
  return {
    message: isEnglish && serverMessage ? serverMessage : translate(interfaceLanguage, 'errors.serverError'),
    suggestDemoMode: status >= 500,
    canRetry: true,
  };
}

function isRetryableTransientError(err: ApiClientError): boolean {
  if (err.kind === 'network') return true;
  if (err.kind === 'http-error') {
    // Only auto-retry transient server overload/gateway timeouts; never retry permanent 4xx
    // or blind-storm 429 rate-limit errors.
    if (err.status === 503 || err.status === 504) return true;
    // Allow bounded retry on 429 ONLY if server explicitly asks for a very short retry window (<= 2s)
    if (err.status === 429 && err.retryAfterSeconds !== undefined && err.retryAfterSeconds <= 2) {
      return true;
    }
  }
  return false;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(
        new ApiClientError({
          message: 'Request cancelled.',
          kind: 'aborted',
          canRetry: true,
        })
      );
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(
        new ApiClientError({
          message: 'Request cancelled.',
          kind: 'aborted',
          canRetry: true,
        })
      );
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function computeBackoffDelayMs(attempt: number, baseMs: number, retryAfterSeconds?: number): number {
  if (retryAfterSeconds !== undefined && retryAfterSeconds > 0) {
    return Math.min(3000, retryAfterSeconds * 1000);
  }
  const exponential = baseMs * 2 ** attempt;
  const jitter = Math.floor(Math.random() * Math.max(20, Math.floor(baseMs * 0.5)));
  return Math.min(4000, exponential + jitter);
}

async function executeSingleFetch<T>(params: {
  url: string;
  normalizedEndpoint: string;
  method: string;
  serializedBody: string | undefined;
  controller: AbortController;
  timeoutMs: number;
  interfaceLanguage: string;
  fetchFn: typeof fetch;
  recordCooldown: boolean;
}): Promise<T> {
  const {
    url,
    normalizedEndpoint,
    method,
    serializedBody,
    controller,
    timeoutMs,
    interfaceLanguage,
    fetchFn,
    recordCooldown,
  } = params;

  let timedOut = false;
  const attemptController = new AbortController();
  const onParentAbort = () => attemptController.abort();
  if (controller.signal.aborted) {
    throw new ApiClientError({
      message: 'Request cancelled.',
      kind: 'aborted',
      canRetry: true,
    });
  }
  controller.signal.addEventListener('abort', onParentAbort, { once: true });

  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          attemptController.abort();
        }, timeoutMs)
      : null;

  try {
    const headers: Record<string, string> = {
      Accept: 'application/json',
    };
    if (serializedBody !== undefined) {
      headers['Content-Type'] = 'application/json';
    }

    const response = await fetchFn(url, {
      method,
      headers,
      body: serializedBody,
      signal: attemptController.signal,
    });

    const contentType = response.headers.get('content-type') ?? '';
    const retryAfterSeconds = parseRetryAfterSeconds(response.headers.get('retry-after'));
    const rawText = await response.text();

    // 1. Detect accidental HTML responses (SPA fallback, gateway HTML error page, wrong proxy)
    if (looksLikeHtml(rawText, contentType)) {
      if (isDevEnvironment()) {
        console.error('[Speak2Learn apiClient] Expected JSON but received HTML:', {
          url,
          status: response.status,
          contentType,
          preview: rawText.slice(0, 140),
        });
      }
      throw new ApiClientError({
        message: translate(interfaceLanguage, 'errors.htmlResponse'),
        kind: 'html-response',
        status: response.status,
        canRetry: true,
        suggestDemoMode: true,
      });
    }

    // 2. Detect empty bodies
    if (!rawText.trim()) {
      if (!response.ok) {
        if (response.status === 429 && recordCooldown) {
          const cooldownSec = retryAfterSeconds ?? 10;
          endpointCooldownUntil.set(normalizedEndpoint, Date.now() + cooldownSec * 1000);
        }
        const mapped = mapHttpErrorMessage(
          response.status,
          undefined,
          interfaceLanguage,
          retryAfterSeconds
        );
        throw new ApiClientError({
          message: mapped.message,
          kind: 'http-error',
          status: response.status,
          canRetry: mapped.canRetry,
          suggestDemoMode: mapped.suggestDemoMode,
          retryAfterSeconds,
        });
      }
      throw new ApiClientError({
        message: translate(interfaceLanguage, 'errors.emptyResponse'),
        kind: 'empty-response',
        status: response.status,
        canRetry: true,
        suggestDemoMode: false,
      });
    }

    // 3. Parse JSON safely
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch {
      if (isDevEnvironment()) {
        console.error('[Speak2Learn apiClient] Malformed JSON response:', {
          url,
          status: response.status,
          contentType,
          preview: rawText.slice(0, 140),
        });
      }
      if (!response.ok) {
        if (response.status === 429 && recordCooldown) {
          const cooldownSec = retryAfterSeconds ?? 10;
          endpointCooldownUntil.set(normalizedEndpoint, Date.now() + cooldownSec * 1000);
        }
        const mapped = mapHttpErrorMessage(
          response.status,
          undefined,
          interfaceLanguage,
          retryAfterSeconds
        );
        throw new ApiClientError({
          message: mapped.message,
          kind: 'http-error',
          status: response.status,
          canRetry: mapped.canRetry,
          suggestDemoMode: mapped.suggestDemoMode,
          retryAfterSeconds,
        });
      }
      throw new ApiClientError({
        message: translate(interfaceLanguage, 'errors.malformedJson'),
        kind: 'malformed-json',
        status: response.status,
        canRetry: true,
        suggestDemoMode: false,
      });
    }

    // 4. Handle structured non-2xx JSON API errors
    if (!response.ok) {
      const errObj =
        parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
      const serverMessage =
        typeof errObj?.error === 'string' ? errObj.error.trim() : undefined;
      const serverCode =
        typeof errObj?.code === 'string' ? errObj.code : undefined;

      if (response.status === 429 && recordCooldown) {
        const cooldownSec = retryAfterSeconds ?? 10;
        endpointCooldownUntil.set(normalizedEndpoint, Date.now() + cooldownSec * 1000);
      }

      const mapped = mapHttpErrorMessage(
        response.status,
        serverMessage,
        interfaceLanguage,
        retryAfterSeconds
      );
      throw new ApiClientError({
        message: mapped.message,
        kind: 'http-error',
        status: response.status,
        code: serverCode,
        canRetry: mapped.canRetry,
        suggestDemoMode: mapped.suggestDemoMode,
        retryAfterSeconds,
      });
    }

    // Clear any stale cooldown on success
    endpointCooldownUntil.delete(normalizedEndpoint);
    return parsed as T;
  } catch (error: unknown) {
    if (error instanceof ApiClientError) {
      throw error;
    }

    const isAbort =
      error instanceof DOMException
        ? error.name === 'AbortError'
        : error instanceof Error && error.name === 'AbortError';

    if (isAbort) {
      if (timedOut) {
        throw new ApiClientError({
          message: translate(interfaceLanguage, 'errors.timeout'),
          kind: 'timeout',
          canRetry: true,
          suggestDemoMode: true,
        });
      }
      throw new ApiClientError({
        message: 'Request cancelled.',
        kind: 'aborted',
        canRetry: true,
      });
    }

    if (isDevEnvironment()) {
      console.error('[Speak2Learn apiClient] Network error:', error);
    }

    throw new ApiClientError({
      message: translate(interfaceLanguage, 'errors.network'),
      kind: 'network',
      canRetry: true,
      suggestDemoMode: true,
    });
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
    controller.signal.removeEventListener('abort', onParentAbort);
  }
}

/**
 * Hardened JSON API client:
 * - Always reads raw text first (never blindly calls response.json())
 * - Detects HTML responses (e.g. SPA fallback / proxy error pages) cleanly
 * - Coalesces duplicate concurrent in-flight requests to prevent burst quota drain
 * - Respects per-endpoint 429 cooldowns and Retry-After headers
 * - Uses bounded exponential backoff + jitter only on retryable transient errors
 * - Never retries permanent 4xx validation/auth errors
 */
export async function requestJson<T>(
  endpoint: string,
  options: RequestJsonOptions = {}
): Promise<T> {
  const {
    method = 'GET',
    body,
    signal,
    timeoutMs = 30_000,
    interfaceLanguage = 'en-US',
    fetchFn = globalThis.fetch,
    baseUrl = getDefaultBaseUrl(),
    maxRetries = 0,
    retryBaseDelayMs = 350,
    deduplicate = true,
    respectCooldown = options.fetchFn === undefined,
  } = options;

  const normalizedEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  const url = `${baseUrl}${normalizedEndpoint}`;

  if (signal?.aborted) {
    throw new ApiClientError({
      message: 'Request cancelled.',
      kind: 'aborted',
      canRetry: true,
    });
  }

  // Enforce active rate-limit cooldown so repeated user clicks or background loops
  // do not keep hammering a rate-limited endpoint.
  if (respectCooldown) {
    const remainingSec = getEndpointCooldownRemainingSeconds(normalizedEndpoint);
    if (remainingSec > 0) {
      const mapped = mapHttpErrorMessage(429, undefined, interfaceLanguage, remainingSec);
      throw new ApiClientError({
        message: mapped.message,
        kind: 'http-error',
        status: 429,
        code: 'RATE_LIMITED',
        canRetry: true,
        suggestDemoMode: true,
        retryAfterSeconds: remainingSec,
      });
    }
  }

  const serializedBody = body !== undefined ? JSON.stringify(body) : undefined;
  const dedupeKey = deduplicate ? `${method}|${url}|${serializedBody ?? ''}` : null;

  let entry: InFlightEntry | undefined;
  if (dedupeKey) {
    entry = inFlightRequests.get(dedupeKey);
  }

  if (!entry) {
    const sharedController = new AbortController();
    const runWithRetries = (async (): Promise<T> => {
      const boundedRetries = Math.max(0, Math.min(3, Math.floor(maxRetries)));
      let lastError: unknown;
      for (let attempt = 0; attempt <= boundedRetries; attempt += 1) {
        try {
          return await executeSingleFetch<T>({
            url,
            normalizedEndpoint,
            method,
            serializedBody,
            controller: sharedController,
            timeoutMs,
            interfaceLanguage,
            fetchFn,
            recordCooldown: respectCooldown,
          });
        } catch (err: unknown) {
          lastError = err;
          const canRetryNow =
            attempt < boundedRetries &&
            err instanceof ApiClientError &&
            isRetryableTransientError(err);
          if (!canRetryNow) {
            throw err;
          }
          const delayMs = computeBackoffDelayMs(
            attempt,
            retryBaseDelayMs,
            err instanceof ApiClientError ? err.retryAfterSeconds : undefined
          );
          await sleepWithAbort(delayMs, sharedController.signal);
        }
      }
      throw lastError;
    })();

    // Prevent unhandled rejection if every waiter aborts before the shared promise settles
    runWithRetries.catch(() => {});

    entry = {
      promise: runWithRetries,
      controller: sharedController,
      waiters: 0,
    };
    if (dedupeKey) {
      inFlightRequests.set(dedupeKey, entry);
      runWithRetries
        .finally(() => {
          if (inFlightRequests.get(dedupeKey) === entry) {
            inFlightRequests.delete(dedupeKey);
          }
        })
        .catch(() => {});
    }
  }

  entry.waiters += 1;

  if (!signal) {
    try {
      return (await entry.promise) as T;
    } finally {
      entry.waiters = Math.max(0, entry.waiters - 1);
    }
  }

  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      entry!.waiters = Math.max(0, entry!.waiters - 1);
      if (entry!.waiters === 0) {
        entry!.controller.abort();
      }
      reject(
        new ApiClientError({
          message: 'Request cancelled.',
          kind: 'aborted',
          canRetry: true,
        })
      );
    };

    signal.addEventListener('abort', onAbort, { once: true });

    entry!.promise
      .then((value) => {
        if (settled) return;
        settled = true;
        signal.removeEventListener('abort', onAbort);
        entry!.waiters = Math.max(0, entry!.waiters - 1);
        resolve(value as T);
      })
      .catch((err: unknown) => {
        if (settled) return;
        settled = true;
        signal.removeEventListener('abort', onAbort);
        entry!.waiters = Math.max(0, entry!.waiters - 1);
        reject(err);
      });
  });
}

export const apiClient = {
  getStatus(options?: { interfaceLanguage?: string; signal?: AbortSignal; fetchFn?: typeof fetch }) {
    return requestJson<ServerStatusResponse>('/api/status', {
      method: 'GET',
      timeoutMs: 10_000,
      maxRetries: options?.fetchFn ? 0 : 1,
      interfaceLanguage: options?.interfaceLanguage,
      signal: options?.signal,
      fetchFn: options?.fetchFn,
    });
  },

  sendTutorMessage(
    payload: TutorRequestPayload,
    options?: { interfaceLanguage?: string; signal?: AbortSignal; fetchFn?: typeof fetch; timeoutMs?: number }
  ) {
    return requestJson<TutorApiResponse>('/api/tutor', {
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 30_000,
      maxRetries: options?.fetchFn ? 0 : 1,
      retryBaseDelayMs: 500,
      interfaceLanguage: options?.interfaceLanguage,
      signal: options?.signal,
      fetchFn: options?.fetchFn,
    });
  },

  synthesizeSpeech(
    payload: { text: string; languageCode: string; rate?: number; pitch?: number },
    options?: { interfaceLanguage?: string; signal?: AbortSignal; fetchFn?: typeof fetch; timeoutMs?: number }
  ) {
    return requestJson<TtsApiResponse>('/api/tts', {
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 20_000,
      maxRetries: options?.fetchFn ? 0 : 1,
      retryBaseDelayMs: 400,
      interfaceLanguage: options?.interfaceLanguage,
      signal: options?.signal,
      fetchFn: options?.fetchFn,
    });
  },

  interpretVoiceCommand(
    payload: VoiceInterpretRequestPayload,
    options?: { interfaceLanguage?: string; signal?: AbortSignal; fetchFn?: typeof fetch; timeoutMs?: number }
  ) {
    return requestJson<VoiceInterpretResponse>('/api/voice/interpret', {
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 8_000,
      maxRetries: 0,
      interfaceLanguage: options?.interfaceLanguage,
      signal: options?.signal,
      fetchFn: options?.fetchFn,
    });
  },
};
