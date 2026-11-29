import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiClientError, requestJson } from './apiClient.ts';

function makeResponse(
  body: string,
  init: { status?: number; contentType?: string } = {}
): Response {
  const headers = new Headers();
  if (init.contentType !== undefined) {
    headers.set('content-type', init.contentType);
  }
  return new Response(body, {
    status: init.status ?? 200,
    headers,
  });
}

test('apiClient returns parsed JSON cleanly on 200 OK', async () => {
  const data = await requestJson<{ ok: boolean; reply: string }>('/api/tutor', {
    method: 'POST',
    body: { message: 'Hi' },
    fetchFn: async () =>
      makeResponse(JSON.stringify({ ok: true, reply: 'Hello!' }), {
        status: 200,
        contentType: 'application/json; charset=utf-8',
      }),
  });

  assert.equal(data.ok, true);
  assert.equal(data.reply, 'Hello!');
});

test('apiClient detects HTML <!doctype html> response and throws user-friendly ApiClientError without raw HTML', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        method: 'POST',
        body: { message: 'Explain gravity' },
        interfaceLanguage: 'en-US',
        fetchFn: async () =>
          makeResponse('<!doctype html><html><body>SPA fallback</body></html>', {
            status: 200,
            contentType: 'text/html; charset=utf-8',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'html-response');
      assert.equal(err.canRetry, true);
      assert.equal(err.suggestDemoMode, true);
      assert.doesNotMatch(err.message, /<!doctype/i);
      assert.doesNotMatch(err.message, /unexpected token/i);
      assert.match(err.message, /unexpected web page|Local Demo Mode/i);
      return true;
    }
  );
});

test('apiClient detects malformed JSON cleanly', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        fetchFn: async () =>
          makeResponse('{"reply": "cut off', {
            status: 200,
            contentType: 'application/json',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'malformed-json');
      assert.equal(err.canRetry, true);
      assert.doesNotMatch(err.message, /SyntaxError|JSON\.parse/i);
      return true;
    }
  );
});

test('apiClient detects empty 200 response cleanly', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        fetchFn: async () =>
          makeResponse('   ', {
            status: 200,
            contentType: 'application/json',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'empty-response');
      assert.equal(err.canRetry, true);
      return true;
    }
  );
});

test('apiClient maps HTTP 400 validation errors without suggesting demo fallback', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        fetchFn: async () =>
          makeResponse(JSON.stringify({ error: 'Please provide a question or message.' }), {
            status: 400,
            contentType: 'application/json',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'http-error');
      assert.equal(err.status, 400);
      assert.equal(err.canRetry, false);
      assert.equal(err.suggestDemoMode, false);
      assert.equal(err.message, 'Please provide a question or message.');
      return true;
    }
  );
});

test('apiClient maps HTTP 404 JSON error cleanly', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/nonexistent', {
        fetchFn: async () =>
          makeResponse(JSON.stringify({ error: 'API route not found.' }), {
            status: 404,
            contentType: 'application/json',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.status, 404);
      assert.equal(err.suggestDemoMode, true);
      return true;
    }
  );
});

test('apiClient maps HTTP 429 rate-limit error with localized Tamil message and suggests Local Demo Mode', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        interfaceLanguage: 'ta-IN',
        fetchFn: async () =>
          makeResponse(JSON.stringify({ code: 'RATE_LIMITED' }), {
            status: 429,
            contentType: 'application/json',
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.status, 429);
      assert.equal(err.canRetry, true);
      assert.equal(err.suggestDemoMode, true);
      assert.match(err.message, /உள்ளூர் டெமோ|AI/);
      return true;
    }
  );
});

test('apiClient maps HTTP 500 and HTTP 502 server errors with retry + demo mode recovery', async () => {
  for (const status of [500, 502] as const) {
    await assert.rejects(
      () =>
        requestJson('/api/tutor', {
          fetchFn: async () =>
            makeResponse(JSON.stringify({ code: 'UPSTREAM_ERROR' }), {
              status,
              contentType: 'application/json',
            }),
        }),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.status, status);
        assert.equal(err.canRetry, true);
        assert.equal(err.suggestDemoMode, true);
        return true;
      }
    );
  }
});

test('apiClient aborts cleanly on timeout', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        timeoutMs: 25,
        fetchFn: async (_input, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener('abort', () => {
              const abortErr = new Error('The operation was aborted.');
              abortErr.name = 'AbortError';
              reject(abortErr);
            });
          }),
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'timeout');
      assert.equal(err.canRetry, true);
      assert.equal(err.suggestDemoMode, true);
      return true;
    }
  );
});

test('apiClient maps network failures cleanly without leaking stack traces', async () => {
  await assert.rejects(
    () =>
      requestJson('/api/tutor', {
        fetchFn: async () => {
          throw new TypeError('Failed to fetch');
        },
      }),
    (err: unknown) => {
      assert.ok(err instanceof ApiClientError);
      assert.equal(err.kind, 'network');
      assert.equal(err.canRetry, true);
      assert.equal(err.suggestDemoMode, true);
      assert.match(err.message, /connect|network/i);
      return true;
    }
  );
});
