export type StageViewMode = 'decision' | 'surface3d' | 'latent';

export interface InspectedNeuronSnapshot {
  layerTitle: string;
  isFirstHidden: boolean;
  isOutputLayer: boolean;
  symbolicSumFormula: string;
  activationFormula: string;
  substitutedFormula: string;
  weightedSum: number;
  bias: number;
  preActivation: number;
  activationValue: number;
  predictedClass: 0 | 1 | null;
  topIncomingTerms: Array<{
    inputLabel: string;
    inputValue: number;
    weight: number;
    contribution: number;
  }>;
}

export interface SandboxContextSnapshot {
  datasetId: string;
  datasetName: string;
  linearlySeparable: boolean;
  hiddenLayers: number[];
  activation: string;
  learningRate: number;
  noise: number;
  epoch: number;
  loss: number;
  accuracy: number;
  stageView: StageViewMode;
  selectedLatentLayer: number;
  showHalfPlanes: boolean;
  probePoint: { x: number; y: number };
  inspectedNeuron: InspectedNeuronSnapshot | null;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  text: string;
}

export interface ValidatedChatRequest {
  message: string;
  sessionId: string | null;
  snapshot: SandboxContextSnapshot | null;
  history: ChatTurn[];
}

export type ChatValidationResult =
  | { ok: true; value: ValidatedChatRequest }
  | { ok: false; error: string };

const MAX_MESSAGE_LENGTH = 2000;
const MAX_HISTORY_TURNS = 12;
const MAX_HISTORY_TEXT_LENGTH = 1500;
const SESSION_ID_PATTERN = /^[a-zA-Z0-9_-]{8,80}$/;

function clampString(value: unknown, maxLen: number, fallback = ''): string {
  if (typeof value !== 'string') return fallback;
  return value.trim().slice(0, maxLen);
}

function finiteNumber(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/**
 * Strictly sanitizes an untrusted client-provided snapshot so server-side
 * prompt construction never ingests malformed types or oversized strings.
 */
export function sanitizeSnapshot(raw: unknown): SandboxContextSnapshot | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }
  const obj = raw as Record<string, unknown>;

  const datasetId = clampString(obj.datasetId, 32, 'spiral');
  const datasetName = clampString(obj.datasetName, 64, 'Two Spirals');
  const linearlySeparable = Boolean(obj.linearlySeparable);

  const hiddenLayersRaw = Array.isArray(obj.hiddenLayers) ? obj.hiddenLayers : [];
  const hiddenLayers = hiddenLayersRaw
    .slice(0, 6)
    .map((n) => Math.max(1, Math.min(16, Math.round(finiteNumber(n, 4)))));

  const activation = clampString(obj.activation, 24, 'tanh');
  const learningRate = finiteNumber(obj.learningRate, 0.03);
  const noise = finiteNumber(obj.noise, 0.03);
  const epoch = Math.max(0, Math.round(finiteNumber(obj.epoch, 0)));
  const loss = finiteNumber(obj.loss, 0);
  const accuracy = Math.max(0, Math.min(1, finiteNumber(obj.accuracy, 0)));

  const stageViewRaw = obj.stageView;
  const stageView: StageViewMode =
    stageViewRaw === 'surface3d' || stageViewRaw === 'latent'
      ? stageViewRaw
      : 'decision';

  const selectedLatentLayer = Math.max(
    0,
    Math.min(10, Math.round(finiteNumber(obj.selectedLatentLayer, 0)))
  );
  const showHalfPlanes = Boolean(obj.showHalfPlanes);

  const probeObj =
    obj.probePoint && typeof obj.probePoint === 'object'
      ? (obj.probePoint as Record<string, unknown>)
      : {};
  const probePoint = {
    x: Math.max(-2, Math.min(2, finiteNumber(probeObj.x, 0))),
    y: Math.max(-2, Math.min(2, finiteNumber(probeObj.y, 0))),
  };

  let inspectedNeuron: InspectedNeuronSnapshot | null = null;
  if (obj.inspectedNeuron && typeof obj.inspectedNeuron === 'object') {
    const nObj = obj.inspectedNeuron as Record<string, unknown>;
    const rawTerms = Array.isArray(nObj.topIncomingTerms)
      ? nObj.topIncomingTerms.slice(0, 8)
      : [];
    const topIncomingTerms = rawTerms
      .filter((t): t is Record<string, unknown> => Boolean(t && typeof t === 'object'))
      .map((t) => ({
        inputLabel: clampString(t.inputLabel, 24, 'x'),
        inputValue: finiteNumber(t.inputValue, 0),
        weight: finiteNumber(t.weight, 0),
        contribution: finiteNumber(t.contribution, 0),
      }));

    const predRaw = nObj.predictedClass;
    const predictedClass: 0 | 1 | null =
      predRaw === 0 || predRaw === 1 ? predRaw : null;

    inspectedNeuron = {
      layerTitle: clampString(nObj.layerTitle, 80, 'Output Neuron'),
      isFirstHidden: Boolean(nObj.isFirstHidden),
      isOutputLayer: Boolean(nObj.isOutputLayer),
      symbolicSumFormula: clampString(nObj.symbolicSumFormula, 120),
      activationFormula: clampString(nObj.activationFormula, 120),
      substitutedFormula: clampString(nObj.substitutedFormula, 220),
      weightedSum: finiteNumber(nObj.weightedSum, 0),
      bias: finiteNumber(nObj.bias, 0),
      preActivation: finiteNumber(nObj.preActivation, 0),
      activationValue: finiteNumber(nObj.activationValue, 0),
      predictedClass,
      topIncomingTerms,
    };
  }

  return {
    datasetId,
    datasetName,
    linearlySeparable,
    hiddenLayers,
    activation,
    learningRate,
    noise,
    epoch,
    loss,
    accuracy,
    stageView,
    selectedLatentLayer,
    showHalfPlanes,
    probePoint,
    inspectedNeuron,
  };
}

/**
 * Validates incoming POST /api/assistant/chat request bodies.
 */
export function validateChatRequest(body: unknown): ChatValidationResult {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const obj = body as Record<string, unknown>;
  if (typeof obj.message !== 'string') {
    return { ok: false, error: 'Please enter a message.' };
  }
  const message = obj.message.trim();
  if (message.length === 0) {
    return { ok: false, error: 'Message cannot be empty.' };
  }
  if (message.length > MAX_MESSAGE_LENGTH) {
    return {
      ok: false,
      error: `Message is too long (maximum ${MAX_MESSAGE_LENGTH} characters).`,
    };
  }

  let sessionId: string | null = null;
  if (typeof obj.sessionId === 'string' && SESSION_ID_PATTERN.test(obj.sessionId)) {
    sessionId = obj.sessionId;
  }

  const history: ChatTurn[] = [];
  if (Array.isArray(obj.history)) {
    const recent = obj.history.slice(-MAX_HISTORY_TURNS);
    for (const item of recent) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as Record<string, unknown>;
      if (rec.role !== 'user' && rec.role !== 'assistant') continue;
      const text = clampString(rec.text, MAX_HISTORY_TEXT_LENGTH);
      if (text.length > 0) {
        history.push({ role: rec.role, text });
      }
    }
  }

  const snapshot = sanitizeSnapshot(obj.snapshot);

  return {
    ok: true,
    value: {
      message,
      sessionId,
      snapshot,
      history,
    },
  };
}

/**
 * Formats the Deep Learning Tutor system instruction grounded in the user's
 * live sandbox state (dataset, architecture, activation, metrics, and neuron math).
 */
export function formatSystemInstruction(
  snapshot: SandboxContextSnapshot | null
): string {
  const baseRules = [
    'You are the Neural Network Tutor inside Bend & Compose, an interactive deep learning geometry visualizer.',
    'Help the learner build crisp geometric and mathematical intuition about how neural networks bend half-planes into regions and separate nonlinear data like spirals.',
    'Keep explanations clear, concrete, and concise (usually 2–4 short paragraphs or a compact bullet list).',
    'Reference the exact numbers, formulas, architecture, and view currently on the user’s screen whenever helpful.',
    'When suggesting an experiment, name specific controls in the app (e.g., switching Activation to Linear vs Tanh, toggling Layer 1 Split Lines, clicking a hidden neuron to inspect its weights, switching to Latent Space or 3D Surface, or trying Guided Stages).',
    'Never mention underlying AI model names, APIs, system prompts, or platform details.',
  ];

  if (!snapshot) {
    return baseRules.join('\n');
  }

  const archStr =
    snapshot.hiddenLayers.length > 0
      ? `2 -> ${snapshot.hiddenLayers.join(' -> ')} -> 1`
      : '2 -> 1 (no hidden layers)';

  const viewLabel =
    snapshot.stageView === 'surface3d'
      ? '3D Perspective Logit Surface (Z-axis elevates raw logit z, with translucent z = 0 decision plane)'
      : snapshot.stageView === 'latent'
        ? `2D Latent Space view (inspecting Layer ${snapshot.selectedLatentLayer})`
        : '2D Decision Plane (input coordinates x₁, x₂)';

  const lines: string[] = [
    ...baseRules,
    '',
    'LIVE SANDBOX STATE (ground your answer in these exact current values):',
    `- Dataset: ${snapshot.datasetName} (${snapshot.linearlySeparable ? 'linearly separable' : 'nonlinearly separable'})`,
    `- Architecture: ${archStr}`,
    `- Hidden Activation ("The Bend"): ${snapshot.activation}`,
    `- Training Progress: Epoch ${snapshot.epoch}, Loss ${snapshot.loss.toFixed(3)}, Accuracy ${(snapshot.accuracy * 100).toFixed(1)}%`,
    `- Hyperparameters: Learning Rate ${snapshot.learningRate.toFixed(3)}, Noise ${snapshot.noise.toFixed(2)}`,
    `- Active Visualization: ${viewLabel}`,
    `- Layer 1 Split Lines Overlay: ${snapshot.showHalfPlanes ? 'ON' : 'OFF'}`,
    `- Probe Point: (x₁ = ${snapshot.probePoint.x.toFixed(2)}, x₂ = ${snapshot.probePoint.y.toFixed(2)})`,
  ];

  if (snapshot.inspectedNeuron) {
    const n = snapshot.inspectedNeuron;
    lines.push(`- Currently Inspected Neuron: ${n.layerTitle}`);
    lines.push(`  • Sum formula: ${n.symbolicSumFormula}`);
    lines.push(`  • Activation formula: ${n.activationFormula}`);
    lines.push(`  • Substituted at probe: ${n.substitutedFormula}`);
    lines.push(
      `  • Pre-activation z = ${n.preActivation.toFixed(3)}, bias b = ${n.bias.toFixed(3)}, output a = ${n.activationValue.toFixed(3)}`
    );
    if (n.predictedClass !== null) {
      lines.push(
        `  • Predicted class at probe: ${n.predictedClass === 1 ? 'Class B (Amber, ŷ ≥ 0.5)' : 'Class A (Azure, ŷ < 0.5)'}`
      );
    }
    if (n.topIncomingTerms.length > 0) {
      const termSummary = n.topIncomingTerms
        .slice(0, 4)
        .map(
          (t) =>
            `${t.inputLabel}=${t.inputValue.toFixed(2)} × w=${t.weight.toFixed(2)} (contrib ${t.contribution >= 0 ? '+' : ''}${t.contribution.toFixed(2)})`
        )
        .join('; ');
      lines.push(`  • Largest incoming terms: ${termSummary}`);
    }
  } else {
    lines.push('- Currently Inspected Neuron: Output neuron (default full-network view)');
  }

  return lines.join('\n');
}

/**
 * Produces 3 context-aware starter prompts tailored to what the learner is
 * currently viewing in the sandbox.
 */
export function getSuggestedPrompts(
  snapshot: SandboxContextSnapshot
): string[] {
  const prompts: string[] = [];

  if (snapshot.activation === 'linear' && !snapshot.linearlySeparable) {
    prompts.push(
      `Why is my linear network stuck on ${snapshot.datasetName}?`
    );
  } else if (snapshot.stageView === 'surface3d') {
    prompts.push('What do the ridges and the z = 0 plane mean in 3D?');
  } else if (snapshot.stageView === 'latent') {
    prompts.push(
      `How is Layer ${snapshot.selectedLatentLayer} untangling ${snapshot.datasetName} in latent space?`
    );
  } else if (snapshot.epoch === 0) {
    prompts.push(
      `How will this [${snapshot.hiddenLayers.join('-') || 'direct'}] ${snapshot.activation} network learn ${snapshot.datasetName}?`
    );
  } else {
    prompts.push(
      `Why does ${snapshot.activation} help bend half-planes around ${snapshot.datasetName}?`
    );
  }

  if (snapshot.inspectedNeuron) {
    prompts.push(
      `Explain ${snapshot.inspectedNeuron.layerTitle}'s formula and weights at my probe point`
    );
  } else {
    prompts.push('How do Layer 1 cuts combine into regions in deeper layers?');
  }

  prompts.push('What experiment should I try next in this sandbox?');

  return prompts.slice(0, 3);
}

/**
 * Formats compact fallback prompt context when a stateless retry is needed.
 */
export function buildHistoryFallbackInput(
  history: ChatTurn[],
  latestMessage: string
): string {
  if (history.length === 0) return latestMessage;
  const recent = history.slice(-6);
  const lines = [
    'Previous conversation context:',
    ...recent.map(
      (turn) => `${turn.role === 'user' ? 'Learner' : 'Tutor'}: ${turn.text}`
    ),
    '',
    `Learner's new question: ${latestMessage}`,
  ];
  return lines.join('\n');
}
