import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  MessageSquare,
  RotateCcw,
  Send,
  Square,
  X,
} from 'lucide-react';
import {
  getSuggestedPrompts,
  type ChatTurn,
  type SandboxContextSnapshot,
} from '../nn/assistantPrompt';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  error?: boolean;
}

interface AssistantChatDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  snapshot: SandboxContextSnapshot;
}

/**
 * Safely formats inline bold (**text**) and inline code (`code`) into React nodes
 * without ever injecting raw HTML.
 */
function renderInlineFormatting(line: string, keyPrefix: string): React.ReactNode[] {
  const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (token.startsWith('**') && token.endsWith('**') && token.length > 4) {
      return (
        <strong key={key} className="font-semibold text-slate-900">
          {token.slice(2, -2)}
        </strong>
      );
    }
    if (token.startsWith('`') && token.endsWith('`') && token.length > 2) {
      return (
        <code
          key={key}
          className="font-mono text-[12px] bg-slate-200/70 text-slate-900 px-1 py-0.5 rounded"
        >
          {token.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={key}>{token}</React.Fragment>;
  });
}

function FormattedAssistantText({ text }: { text: string }) {
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="flex flex-col gap-2">
      {blocks.map((block, bIdx) => {
        const lines = block
          .split('\n')
          .map((l) => l.trimEnd())
          .filter((l) => l.trim().length > 0);
        if (lines.length === 0) return null;

        const isBulletList = lines.every((l) => /^[-*•]\s+/.test(l.trim()));
        if (isBulletList) {
          return (
            <ul key={bIdx} className="list-disc pl-4 flex flex-col gap-1">
              {lines.map((line, lIdx) => (
                <li key={lIdx} className="leading-relaxed">
                  {renderInlineFormatting(
                    line.trim().replace(/^[-*•]\s+/, ''),
                    `${bIdx}-${lIdx}`
                  )}
                </li>
              ))}
            </ul>
          );
        }

        return (
          <p key={bIdx} className="leading-relaxed whitespace-pre-wrap">
            {lines.map((line, lIdx) => (
              <React.Fragment key={lIdx}>
                {lIdx > 0 && <br />}
                {renderInlineFormatting(line, `${bIdx}-${lIdx}`)}
              </React.Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}

export const AssistantChatDrawer: React.FC<AssistantChatDrawerProps> = ({
  isOpen,
  onClose,
  snapshot,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [lastFailedMessage, setLastFailedMessage] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const suggestedPrompts = useMemo(
    () => getSuggestedPrompts(snapshot),
    [snapshot]
  );

  // Auto-scroll to latest message or streamed token
  useEffect(() => {
    if (!isOpen) return;
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isStreaming, isOpen]);

  // Focus input when opened and allow Escape to close
  useEffect(() => {
    if (!isOpen) return;
    const timer = window.setTimeout(() => {
      inputRef.current?.focus();
    }, 80);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [isOpen, onClose]);

  const stopStreaming = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsStreaming(false);
  };

  const handleResetChat = () => {
    stopStreaming();
    const prevSession = sessionId;
    setMessages([]);
    setErrorBanner(null);
    setLastFailedMessage(null);
    setSessionId(null);
    if (prevSession) {
      fetch('/api/assistant/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: prevSession }),
      }).catch(() => {
        // Ignore cleanup errors
      });
    }
  };

  const sendMessage = async (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || isStreaming) return;

    setErrorBanner(null);
    setLastFailedMessage(null);
    setInputValue('');

    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;

    const priorHistory: ChatTurn[] = messages
      .filter((m) => !m.error && m.text.trim().length > 0)
      .slice(-10)
      .map((m) => ({ role: m.role, text: m.text }));

    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', text: trimmed },
      { id: assistantMsgId, role: 'assistant', text: '' },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;
    setIsStreaming(true);

    try {
      const response = await fetch('/api/assistant/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: trimmed,
          sessionId,
          snapshot,
          history: priorHistory,
        }),
        signal: controller.signal,
      });

      const contentType = response.headers.get('content-type') || '';

      if (!response.ok) {
        let errorMessage = `Request failed (${response.status}).`;
        if (contentType.includes('application/json')) {
          const errJson = (await response.json()) as { error?: string };
          if (errJson.error) errorMessage = errJson.error;
        }
        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error('Streaming response body was unavailable.');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let accumulated = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() ?? '';

        for (const rawEvent of events) {
          const dataLines = rawEvent
            .split('\n')
            .filter((line) => line.startsWith('data:'))
            .map((line) => line.slice(5).trim());

          if (dataLines.length === 0) continue;
          const payloadStr = dataLines.join('\n');

          let parsed: {
            type?: string;
            text?: string;
            sessionId?: string;
            message?: string;
          };
          try {
            parsed = JSON.parse(payloadStr);
          } catch {
            continue;
          }

          if (parsed.type === 'delta' && typeof parsed.text === 'string') {
            accumulated += parsed.text;
            const snapshotText = accumulated;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, text: snapshotText } : m
              )
            );
          } else if (
            parsed.type === 'done' &&
            typeof parsed.sessionId === 'string'
          ) {
            setSessionId(parsed.sessionId);
          } else if (parsed.type === 'error') {
            throw new Error(
              parsed.message || 'The tutor encountered an error while replying.'
            );
          }
        }
      }

      if (!accumulated.trim()) {
        throw new Error(
          'No response text was received from the tutor. Please try again.'
        );
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setMessages((prev) =>
          prev.filter(
            (m) => !(m.id === assistantMsgId && m.text.trim().length === 0)
          )
        );
      } else {
        const errMsg =
          err instanceof Error
            ? err.message
            : 'Unable to reach the tutor right now.';
        setErrorBanner(errMsg);
        setLastFailedMessage(trimmed);
        setMessages((prev) =>
          prev.filter(
            (m) => !(m.id === assistantMsgId && m.text.trim().length === 0)
          )
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void sendMessage(inputValue);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      void sendMessage(inputValue);
    }
  };

  if (!isOpen) return null;

  const archSummary =
    snapshot.hiddenLayers.length > 0
      ? `[${snapshot.hiddenLayers.join('-')}]`
      : '[direct]';
  const viewSummary =
    snapshot.stageView === 'surface3d'
      ? '3D Surface'
      : snapshot.stageView === 'latent'
        ? `Latent L${snapshot.selectedLatentLayer}`
        : 'Decision Plane';

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Neural Network Tutor"
      data-testid="assistant-chat-drawer"
    >
      {/* Subtle backdrop */}
      <button
        type="button"
        aria-label="Close tutor panel"
        onClick={onClose}
        className="flex-1 bg-slate-900/20 backdrop-blur-[1px] cursor-default"
      />

      {/* Slide-over panel */}
      <aside className="relative w-full max-w-[430px] h-full bg-white border-l border-slate-200 shadow-2xl flex flex-col">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-3 shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <MessageSquare className="w-4 h-4 text-sky-600 shrink-0" />
              <h2 className="text-sm font-bold text-slate-900 truncate">
                Neural Network Tutor
              </h2>
            </div>
            <p className="text-[11px] font-mono text-slate-500 mt-0.5 truncate">
              {snapshot.datasetName} · {snapshot.activation} {archSummary} ·{' '}
              {(snapshot.accuracy * 100).toFixed(1)}%
            </p>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={handleResetChat}
              title="New conversation"
              aria-label="Start new conversation"
              disabled={messages.length === 0 && !errorBanner}
              className="p-2 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Close tutor"
              aria-label="Close tutor"
              className="p-2 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Live Sandbox Grounding Strip */}
        <div className="px-5 py-2 bg-slate-50 border-b border-slate-200/80 text-[11px] text-slate-600 flex items-center justify-between gap-2 shrink-0">
          <span className="truncate">
            Viewing <strong className="font-semibold text-slate-800">{viewSummary}</strong>
            {snapshot.inspectedNeuron
              ? ` · ${snapshot.inspectedNeuron.layerTitle}`
              : ''}
          </span>
          <span className="font-mono tabular-nums text-slate-500 shrink-0">
            Epoch {snapshot.epoch}
          </span>
        </div>

        {/* Messages Area */}
        <div
          className="flex-1 overflow-y-auto px-5 py-4 flex flex-col gap-4"
          data-testid="assistant-message-list"
        >
          {messages.length === 0 ? (
            <div className="my-auto flex flex-col gap-4 py-4">
              <div>
                <p className="text-sm font-semibold text-slate-900">
                  Ask anything about your live network
                </p>
                <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                  I can see your current dataset, weights, activation bend, and the exact formula for whichever neuron you are inspecting.
                </p>
              </div>

              <div className="flex flex-col gap-2">
                <span className="text-[11px] font-medium text-slate-400">
                  Suggested questions
                </span>
                {suggestedPrompts.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => void sendMessage(prompt)}
                    className="text-left px-3.5 py-2.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-sky-50 hover:text-sky-800 border border-slate-200 hover:border-sky-200 rounded-xl transition-colors cursor-pointer"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === 'user';
              const isEmptyStreaming =
                !isUser && isStreaming && msg.text.length === 0;

              return (
                <div
                  key={msg.id}
                  data-testid={
                    isUser ? 'assistant-msg-user' : 'assistant-msg-tutor'
                  }
                  className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  <div
                    className={`max-w-[88%] text-[13px] ${
                      isUser
                        ? 'bg-sky-600 text-white rounded-2xl rounded-br-sm px-3.5 py-2.5 leading-relaxed'
                        : 'bg-slate-50 border border-slate-200/90 text-slate-800 rounded-2xl rounded-bl-sm px-3.5 py-2.5'
                    }`}
                  >
                    {isUser ? (
                      <span className="whitespace-pre-wrap">{msg.text}</span>
                    ) : isEmptyStreaming ? (
                      <span className="inline-flex items-center gap-1.5 text-slate-500 text-xs">
                        <span className="w-1.5 h-1.5 rounded-full bg-sky-500 animate-pulse" />
                        <span>Thinking through your network…</span>
                      </span>
                    ) : (
                      <FormattedAssistantText text={msg.text} />
                    )}
                  </div>
                </div>
              );
            })
          )}

          {errorBanner && (
            <div
              role="alert"
              data-testid="assistant-error-banner"
              className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-start gap-2"
            >
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <div className="flex-1 flex flex-col gap-2">
                <span className="leading-relaxed">{errorBanner}</span>
                {lastFailedMessage && !isStreaming && (
                  <button
                    type="button"
                    onClick={() => void sendMessage(lastFailedMessage)}
                    className="self-start px-2.5 py-1 text-[11px] font-semibold text-rose-800 bg-white border border-rose-200 hover:bg-rose-100/70 rounded-md transition-colors cursor-pointer"
                  >
                    Retry
                  </button>
                )}
              </div>
            </div>
          )}

          <div ref={scrollEndRef} />
        </div>

        {/* Composer */}
        <form
          onSubmit={handleSubmit}
          className="p-3.5 border-t border-slate-200 bg-white shrink-0"
        >
          <div className="flex items-end gap-2 bg-slate-50 border border-slate-200 focus-within:border-sky-500 focus-within:bg-white rounded-xl p-2 transition-colors">
            <textarea
              ref={inputRef}
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={2}
              maxLength={2000}
              placeholder="Ask about weights, activations, 3D logits, or spirals..."
              aria-label="Ask the Neural Network Tutor"
              data-testid="assistant-input"
              className="flex-1 resize-none bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none px-1.5 py-1 max-h-32"
            />
            {isStreaming ? (
              <button
                type="button"
                onClick={stopStreaming}
                aria-label="Stop response"
                className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-slate-900 text-white hover:bg-slate-800 transition-colors shrink-0 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!inputValue.trim()}
                aria-label="Send message"
                data-testid="assistant-send-btn"
                className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-sky-600 text-white hover:bg-sky-700 disabled:bg-slate-200 disabled:text-slate-400 disabled:cursor-not-allowed transition-colors shrink-0 cursor-pointer"
              >
                <Send className="w-4 h-4" />
              </button>
            )}
          </div>
          <p className="text-[11px] text-slate-400 mt-1.5 px-1">
            Press Enter to send · Shift+Enter for new line
          </p>
        </form>
      </aside>
    </div>
  );
};
