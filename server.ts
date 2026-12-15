import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { GoogleGenAI } from '@google/genai';
import {
  buildHistoryFallbackInput,
  formatSystemInstruction,
  validateChatRequest,
} from './src/nn/assistantPrompt.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MODEL_ID = 'gemini-4-hydrogen';
const MAX_SESSIONS = 200;

// Maps server-issued opaque sessionId -> last verified interaction.id
const sessionMap = new Map<string, string>();

let cachedApiKey: string | null = null;
let cachedAiClient: GoogleGenAI | null = null;

function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  if (!cachedAiClient || cachedApiKey !== apiKey) {
    cachedApiKey = apiKey;
    cachedAiClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAiClient;
}

function saveSessionInteraction(sessionId: string, interactionId: string): void {
  if (sessionMap.has(sessionId)) {
    sessionMap.delete(sessionId);
  } else if (sessionMap.size >= MAX_SESSIONS) {
    const oldestKey = sessionMap.keys().next().value;
    if (oldestKey) sessionMap.delete(oldestKey);
  }
  sessionMap.set(sessionId, interactionId);
}

function extractErrorDetails(err: unknown): {
  statusCode: number | null;
  message: string;
} {
  if (!err || typeof err !== 'object') {
    return { statusCode: null, message: String(err) };
  }
  const rec = err as Record<string, unknown>;
  const cause =
    rec.cause && typeof rec.cause === 'object'
      ? (rec.cause as Record<string, unknown>)
      : null;

  const statusCode =
    typeof rec.statusCode === 'number'
      ? rec.statusCode
      : typeof cause?.statusCode === 'number'
        ? cause.statusCode
        : null;

  const nestedMsg =
    (cause?.error &&
    typeof cause.error === 'object' &&
    typeof (cause.error as Record<string, unknown>).message === 'string'
      ? ((cause.error as Record<string, unknown>).message as string)
      : null) ||
    (typeof cause?.message === 'string' ? cause.message : null) ||
    (typeof rec.message === 'string' ? rec.message : String(err));

  return { statusCode, message: nestedMsg };
}

function formatApiErrorMessage(err: unknown): { status: number; message: string } {
  const { statusCode, message: raw } = extractErrorDetails(err);
  const statusMatch = raw.match(/\b(400|401|403|404|429|500|502|503)\b/);
  const status = statusCode ?? (statusMatch ? Number(statusMatch[1]) : 500);

  if (status === 403 && /billing|free tier|paid tier/i.test(raw)) {
    return {
      status: 403,
      message:
        'Live tutor responses require an enabled API billing tier or active key for this project. Check Settings -> Secrets and billing settings.',
    };
  }
  if (status === 401 || status === 403 || /api key|permission|unauth/i.test(raw)) {
    return {
      status: 503,
      message:
        'The assistant could not authenticate. Verify that GEMINI_API_KEY is configured in Settings -> Secrets.',
    };
  }
  if (status === 429 || /quota|rate limit|resource exhausted/i.test(raw)) {
    return {
      status: 429,
      message:
        'The tutor is temporarily rate-limited. Please wait a moment and try again.',
    };
  }
  return {
    status: status >= 400 && status < 600 ? status : 500,
    message: 'Unable to reach the tutor right now. Please try again in a moment.',
  };
}

function writeSseEvent(
  res: express.Response,
  payload: Record<string, unknown>
): void {
  if (res.writableEnded) return;
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function runStreamingInteraction(params: {
  ai: GoogleGenAI;
  input: string;
  systemInstruction: string;
  previousInteractionId?: string;
  onDelta: (text: string) => void;
  shouldAbort: () => boolean;
}): Promise<{ interactionId: string | null; emittedText: boolean }> {
  const {
    ai,
    input,
    systemInstruction,
    previousInteractionId,
    onDelta,
    shouldAbort,
  } = params;

  const stream = await ai.interactions.create({
    model: MODEL_ID,
    input,
    system_instruction: systemInstruction,
    ...(previousInteractionId
      ? { previous_interaction_id: previousInteractionId }
      : {}),
    generation_config: { thinking_level: 'low' },
    stream: true,
  });

  let interactionId: string | null = null;
  let emittedText = false;

  for await (const event of stream) {
    if (shouldAbort()) break;

    if (
      (event.event_type === 'interaction.created' ||
        event.event_type === 'interaction.completed') &&
      'interaction' in event &&
      event.interaction?.id
    ) {
      interactionId = event.interaction.id;
    }

    if (
      event.event_type === 'step.delta' &&
      'delta' in event &&
      event.delta &&
      event.delta.type === 'text' &&
      typeof event.delta.text === 'string' &&
      event.delta.text.length > 0
    ) {
      emittedText = true;
      onDelta(event.delta.text);
    }
  }

  return { interactionId, emittedText };
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '64kb' }));

  app.post('/api/assistant/reset', (req, res) => {
    const body = req.body as Record<string, unknown> | undefined;
    const sessionId =
      body && typeof body.sessionId === 'string' ? body.sessionId : null;
    if (sessionId && sessionMap.has(sessionId)) {
      sessionMap.delete(sessionId);
    }
    res.json({ ok: true });
  });

  app.post('/api/assistant/chat', async (req, res) => {
    const validated = validateChatRequest(req.body);
    if (!validated.ok) {
      res.status(400).json({ error: validated.error });
      return;
    }

    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'Assistant is not configured. Add GEMINI_API_KEY in Settings -> Secrets to enable live tutoring.',
      });
      return;
    }

    const { message, sessionId: requestedSessionId, snapshot, history } =
      validated.value;

    const sessionId =
      requestedSessionId && sessionMap.has(requestedSessionId)
        ? requestedSessionId
        : crypto.randomUUID();
    const verifiedPrevInteractionId = sessionMap.get(sessionId);

    const systemInstruction = formatSystemInstruction(snapshot);

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders();

    let clientClosed = false;
    res.on('close', () => {
      if (!res.writableEnded) {
        clientClosed = true;
      }
    });

    try {
      let result: { interactionId: string | null; emittedText: boolean };

      if (verifiedPrevInteractionId) {
        try {
          result = await runStreamingInteraction({
            ai,
            input: message,
            systemInstruction,
            previousInteractionId: verifiedPrevInteractionId,
            onDelta: (text) => writeSseEvent(res, { type: 'delta', text }),
            shouldAbort: () => clientClosed,
          });
        } catch (chainErr) {
          // If the chained interaction expired, retry cleanly with compact history
          sessionMap.delete(sessionId);
          const fallbackInput = buildHistoryFallbackInput(history, message);
          result = await runStreamingInteraction({
            ai,
            input: fallbackInput,
            systemInstruction,
            onDelta: (text) => writeSseEvent(res, { type: 'delta', text }),
            shouldAbort: () => clientClosed,
          });
          if (!result.emittedText) {
            throw chainErr;
          }
        }
      } else {
        const inputText =
          history.length > 0
            ? buildHistoryFallbackInput(history, message)
            : message;
        result = await runStreamingInteraction({
          ai,
          input: inputText,
          systemInstruction,
          onDelta: (text) => writeSseEvent(res, { type: 'delta', text }),
          shouldAbort: () => clientClosed,
        });
      }

      if (result.interactionId) {
        saveSessionInteraction(sessionId, result.interactionId);
      }

      if (!clientClosed) {
        writeSseEvent(res, { type: 'done', sessionId });
      }
    } catch (err) {
      const formatted = formatApiErrorMessage(err);
      if (!clientClosed) {
        writeSseEvent(res, { type: 'error', message: formatted.message });
      }
    } finally {
      if (!res.writableEnded) {
        res.end();
      }
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    const indexHtmlPath = path.join(distDir, 'index.html');
    app.use(express.static(distDir));
    app.get(/^\/(?!api\/).*/, (_req, res) => {
      if (fs.existsSync(indexHtmlPath)) {
        res.sendFile(indexHtmlPath);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
