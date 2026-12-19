import { useCallback, useEffect, useReducer, useRef, useState } from 'react';
import { generationConfig } from '../core/config.js';
import { DEFAULT_DOWNLOAD_LABELS } from '../core/defaults.js';
import type { Retriever } from '../core/retrieve.js';
import type { ChatConfig, PathParser, QaChunk, SourceRef } from '../core/types.js';
import { isModelCached, type LocalProbe, probeLocalBackend, selectQuantization } from '../browser/capabilities.js';
import type { LocalEngine } from '../browser/contract.js';
import type { EngineOptions } from '../browser/engine.js';
import { runLocalAnswer } from '../browser/run.js';
import {
  INITIAL_LOCAL_SESSION,
  isLocalSwitchOn,
  localNotice,
  reduceLocalSession,
  shouldAnswerLocally,
} from '../browser/session.js';
import type { LocalDevice, LocalDtype, WorkerModel } from '../browser/types.js';

export interface LocalTurn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  sources: SourceRef[];
}

export interface LocalAskContext {
  locale: string;
  path: string;
  priorQuery: string | null;
}

export interface UseLocalQaConfig {
  chat: ChatConfig;
  /** Weights to load. Resolve it with `resolveSmallModel` from the manifest. */
  model: WorkerModel;
  loadChunks: (locale: string) => Promise<readonly QaChunk[]> | readonly QaChunk[];
  parsePath: PathParser;
  /** Worker factory forwarded to the engine (Next.js classic or Vite module workers). */
  createWorker?: EngineOptions['createWorker'];
  wasmPaths?: EngineOptions['wasmPaths'];
  /** Replaces the dynamic import of the engine. Mainly a test seam. */
  createEngine?: (options: EngineOptions) => Promise<LocalEngine> | LocalEngine;
  /** Replaces the device probe. Mainly a test seam. */
  probe?: () => Promise<LocalProbe>;
  /** Replaces the Cache API lookup. Mainly a test seam. */
  isCached?: (dtype: LocalDtype) => Promise<boolean>;
  /** Optional custom retriever (e.g. hybrid or Orama adapter). */
  retriever?: Retriever;
}

function disposed(error: unknown): boolean {
  return error instanceof Error && error.message === 'local engine disposed';
}

/**
 * Opt-in local chat. The engine module is imported only after the visitor
 * confirms the download (or the weights are already in the Cache API).
 */
export function useLocalQa(config: UseLocalQaConfig) {
  const [session, dispatch] = useReducer(reduceLocalSession, INITIAL_LOCAL_SESSION);
  const sessionRef = useRef(session);
  const configRef = useRef(config);
  const engineRef = useRef<LocalEngine | null>(null);
  const runRef = useRef(0);
  const askingRef = useRef(false);
  const confirmingRef = useRef(false);
  const [turns, setTurns] = useState<LocalTurn[]>([]);
  const [pending, setPending] = useState(false);

  sessionRef.current = session;
  configRef.current = config;

  const disposeEngine = useCallback(() => {
    runRef.current += 1;
    askingRef.current = false;
    confirmingRef.current = false;
    engineRef.current?.dispose();
    engineRef.current = null;
  }, []);

  useEffect(() => () => {
    disposeEngine();
  }, [disposeEngine]);

  const loadEngine = useCallback(async (gen: number, device: LocalDevice, dtype: LocalDtype) => {
    const current = configRef.current;
    try {
      const variantRevision = current.model.variants?.[dtype]?.revision;
      const effectiveModel = variantRevision
        ? { ...current.model, revision: variantRevision }
        : current.model;
      const options: EngineOptions = {
        model: effectiveModel,
        generation: generationConfig(current.chat),
        wasmPaths: current.wasmPaths ?? current.chat.browser?.wasmPaths,
        createWorker: current.createWorker,
      };
      const create =
        current.createEngine ?? (async (opts: EngineOptions) => {
          const { createLocalEngine } = await import('../browser/engine.js');
          return createLocalEngine(opts);
        });
      const engine = await create(options);
      if (gen !== runRef.current) {
        engine.dispose();
        return;
      }
      if (engineRef.current && engineRef.current !== engine) {
        engineRef.current.dispose();
      }
      engineRef.current = engine;
      await engine.load({
        device,
        dtype,
        onProgress: (progress) => {
          if (gen !== runRef.current) return;
          dispatch({ type: 'progress', progress });
        },
      });
      if (gen !== runRef.current) {
        engine.dispose();
        return;
      }
      confirmingRef.current = false;
      dispatch({ type: 'ready' });
    } catch (error) {
      if (gen !== runRef.current || disposed(error)) return;
      confirmingRef.current = false;
      engineRef.current?.dispose();
      engineRef.current = null;
      dispatch({ type: 'load-error' });
    }
  }, []);

  const toggle = useCallback(() => {
    if (isLocalSwitchOn(sessionRef.current)) {
      disposeEngine();
      setPending(false);
      dispatch({ type: 'toggle-off' });
      return;
    }
    const gen = runRef.current + 1;
    runRef.current = gen;
    dispatch({ type: 'toggle-on' });
    void (async () => {
      try {
        const current = configRef.current;
        const capability = await (current.probe
          ? current.probe()
          : probeLocalBackend(navigator, {
              downloadLabels: current.chat.browser?.downloadLabels,
              wasmMinMemoryGb: current.chat.browser?.wasmMinMemoryGb,
            }));
        if (gen !== runRef.current) return;
        if (!capability.supported) {
          dispatch({ type: 'probe-unsupported' });
          return;
        }
        const availableVariants = current.model.variants
          ? (Object.keys(current.model.variants) as LocalDtype[])
          : undefined;
        const effectiveDtype = selectQuantization(capability, {
          requested: current.model.dtype,
          availableVariants,
        });
        const downloadLabels = {
          ...DEFAULT_DOWNLOAD_LABELS,
          ...current.chat.browser?.downloadLabels,
        };
        const variantLabel = current.model.variants?.[effectiveDtype]?.downloadLabel;
        const downloadLabel =
          variantLabel ??
          (effectiveDtype === capability.dtype
            ? capability.downloadLabel
            : downloadLabels[effectiveDtype]);
        const cached = await (current.isCached
          ? current.isCached(effectiveDtype)
          : isModelCached(current.model.id, effectiveDtype, current.chat.browser?.cacheName));
        if (gen !== runRef.current) return;
        dispatch({
          type: 'probe-ready',
          device: capability.device,
          dtype: effectiveDtype,
          downloadLabel,
          cached,
        });
        if (cached) void loadEngine(gen, capability.device, effectiveDtype);
      } catch {
        if (gen !== runRef.current) return;
        dispatch({ type: 'load-error' });
      }
    })();
  }, [disposeEngine, loadEngine]);

  const confirm = useCallback(() => {
    const current = sessionRef.current;
    if (confirmingRef.current || current.phase !== 'confirm' || !current.device || !current.dtype) return;
    confirmingRef.current = true;
    const gen = runRef.current + 1;
    runRef.current = gen;
    dispatch({ type: 'confirm' });
    void loadEngine(gen, current.device, current.dtype);
  }, [loadEngine]);

  const cancel = useCallback(() => {
    disposeEngine();
    setPending(false);
    dispatch({ type: 'toggle-off' });
  }, [disposeEngine]);

  const ask = useCallback(
    async (query: string, context: LocalAskContext): Promise<'handled' | 'fallback'> => {
      if (!shouldAnswerLocally(sessionRef.current)) return 'fallback';
      if (askingRef.current) return 'handled';
      const engine = engineRef.current;
      if (!engine) {
        dispatch({ type: 'generation-error' });
        return 'fallback';
      }

      const gen = runRef.current;
      askingRef.current = true;
      const current = configRef.current;
      const userId = crypto.randomUUID();
      const assistantId = crypto.randomUUID();
      setPending(true);
      setTurns((previous) => [
        ...previous,
        { id: userId, role: 'user', text: query, sources: [] },
        { id: assistantId, role: 'assistant', text: '', sources: [] },
      ]);

      try {
        const result = await runLocalAnswer({
          engine,
          config: current.chat,
          loadChunks: current.loadChunks,
          parsePath: current.parsePath,
          query,
          priorQuery: context.priorQuery,
          locale: context.locale,
          path: context.path,
          retriever: current.retriever,
          onToken: (text) => {
            if (gen !== runRef.current) return;
            setTurns((previous) =>
              previous.map((turn) =>
                turn.id === assistantId ? { ...turn, text: turn.text + text } : turn
              )
            );
          },
        });
        if (gen !== runRef.current) return 'handled';
        setTurns((previous) =>
          previous.map((turn) =>
            turn.id === assistantId ? { ...turn, text: result.text, sources: result.sources } : turn
          )
        );
        return 'handled';
      } catch (error) {
        if (gen !== runRef.current) return 'fallback';
        setTurns((previous) =>
          previous.filter((turn) => turn.id !== userId && turn.id !== assistantId)
        );
        if (!disposed(error)) {
          dispatch({ type: 'generation-error' });
          disposeEngine();
        }
        return 'fallback';
      } finally {
        if (gen === runRef.current) {
          askingRef.current = false;
          setPending(false);
        }
      }
    },
    [disposeEngine]
  );

  return {
    session,
    turns,
    pending,
    switchOn: isLocalSwitchOn(session),
    notice: localNotice(session),
    toggle,
    confirm,
    cancel,
    ask,
  };
}
