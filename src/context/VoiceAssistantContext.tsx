import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { LANGUAGE_PRACTICE_PACKS, LANGUAGE_SCENARIOS } from '../data/exploreData';
import { getLanguageOption } from '../data/languages';
import { useVoiceAssistant } from '../hooks/useVoiceAssistant';
import { translate } from '../i18n/translations';
import { apiClient, getEndpointCooldownRemainingSeconds } from '../services/apiClient';
import { computeCurrentStreak, getTodayDateKey } from '../store/storage';
import type { VoiceState } from '../types/tutor';
import { extractPageReadingSegments, type DomDocumentLike } from '../voice/pageReader';
import type { VoiceDiagnostics, VoicePlaybackTier } from '../voice/voiceEngine';
import {
  VoiceCommandEngine,
  type CommandExecutorDeps,
} from '../voice/voiceCommandEngine';
import { getSuggestedCommandsForPage } from '../voice/voiceActionRegistry';
import type {
  ConfirmationRequest,
  GlobalVoiceState,
  VoiceCommandResult,
  VoiceContextSnapshot,
  VoiceIntent,
} from '../voice/voiceTypes';
import { useApp } from './AppContext';

export type PageReadingStatus = 'idle' | 'reading' | 'paused' | 'stopped';

export interface VoiceAssistantContextValue {
  // Support & state machine
  sttSupported: boolean;
  ttsSupported: boolean;
  globalVoiceState: GlobalVoiceState;
  legacyVoiceState: VoiceState;
  isListening: boolean;
  isSpeaking: boolean;
  isPaused: boolean;
  isLoadingAudio: boolean;
  isProcessingCommand: boolean;
  speakingMessageId: string | null;
  activePlaybackTier: VoicePlaybackTier | null;
  activeProviderLabel: string | null;
  interimTranscript: string;
  lastTranscript: string;
  lastActionLabel: string;
  lastSpokenFeedback: string | null;
  voiceNotice: string | null;
  voiceWarning: string | null;
  availableVoices: SpeechSynthesisVoice[];
  hasNativeVoiceFor: (langCode: string) => boolean;
  getVoiceDiagnostics: (targetLang: string) => VoiceDiagnostics;

  // Complete Page Reading ("Read This Page")
  pageReadingStatus: PageReadingStatus;
  pageReadingProgress: { current: number; total: number } | null;
  readingAnnouncement: string;
  readCurrentPage: () => {
    started: boolean;
    segmentCount: number;
    scope?: string;
    reason?: string;
  };
  pausePageReading: () => void;
  resumePageReading: () => void;
  stopPageReading: () => void;

  // Global Panel & Confirmations
  panelOpen: boolean;
  setPanelOpen: (open: boolean) => void;
  togglePanel: () => void;
  pendingConfirmation: ConfirmationRequest | null;
  confirmPendingAction: () => Promise<void>;
  cancelPendingAction: () => void;
  suggestedCommands: string[];

  // Core Controls
  startListening: (options?: {
    recognitionLangOverride?: string;
    onCustomCapture?: (transcript: string) => void;
    openPanel?: boolean;
  }) => void;
  stopListening: () => void;
  executeVoiceCommand: (transcript: string) => Promise<VoiceCommandResult>;
  speakText: (
    text: string,
    langCode: string,
    messageId?: string,
    options?: { resumeHandsFreeAfter?: boolean }
  ) => void;
  replayLastSpoken: () => void;
  pauseSpeaking: () => void;
  resumeSpeaking: () => void;
  stopSpeaking: (markInterrupted?: boolean) => void;
  testVoice: (langCode: string, voiceURI?: string) => void;
  clearVoiceNotice: () => void;
  setProcessingState: (processing: boolean) => void;
}

const VoiceAssistantContext = createContext<VoiceAssistantContextValue | null>(null);

const FEMALE_VOICE_HINTS = [
  'female', 'woman', 'samantha', 'victoria', 'karen', 'moira', 'tessa', 'fiona',
  'veena', 'zira', 'aria', 'jenny', 'sara', 'kalpana', 'heera', 'valluvar-f',
  'pallavi', 'lekha', 'google uk english female', 'google हिन्दी',
];

const MALE_VOICE_HINTS = [
  'male', 'man', 'alex', 'daniel', 'fred', 'david', 'mark', 'guy', 'ryan',
  'rishi', 'hemant', 'valluvar', 'google uk english male',
];

export function VoiceAssistantProvider({ children }: { children: ReactNode }) {
  const app = useApp();
  const [panelOpen, setPanelOpen] = useState(false);
  const [isProcessingCommand, setIsProcessingCommand] = useState(false);
  const [executingLabel, setExecutingLabel] = useState<string | null>(null);
  const [lastTranscript, setLastTranscript] = useState('');
  const [lastActionLabel, setLastActionLabel] = useState('Tap and speak.');
  const [lastSpokenFeedback, setLastSpokenFeedback] = useState<string | null>(null);
  const [pendingConfirmation, setPendingConfirmation] =
    useState<ConfirmationRequest | null>(null);
  const [pendingLanguageClarificationCode, setPendingLanguageClarificationCode] =
    useState<string | null>(null);
  const [recognitionLangOverride, setRecognitionLangOverride] = useState<string | null>(
    null
  );

  // Page reading state machine
  const [pageReadingStatus, setPageReadingStatus] = useState<PageReadingStatus>('idle');
  const [pageReadingProgress, setPageReadingProgress] = useState<{
    current: number;
    total: number;
  } | null>(null);
  const [readingAnnouncement, setReadingAnnouncement] = useState('');

  const pageReadingSessionRef = useRef(0);
  const pageReadingStatusRef = useRef<PageReadingStatus>('idle');
  const stoppedIndicatorTimerRef = useRef<number | null>(null);
  const prevPageRef = useRef(app.currentPage);

  pageReadingStatusRef.current = pageReadingStatus;

  const engineRef = useRef<VoiceCommandEngine>(new VoiceCommandEngine(1500));
  const customCaptureRef = useRef<((transcript: string) => void) | null>(null);
  const lastSpokenFeedbackRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const consecutiveEmptyRetriesRef = useRef<number>(0);
  const executeCommandRef = useRef<(transcript: string) => Promise<VoiceCommandResult>>(
    async () => ({ executed: false, statusLabel: 'Ready' })
  );

  const effectiveRecognitionLang =
    recognitionLangOverride ?? app.settings.recognitionLanguage;

  const effectiveHandsFree =
    app.currentPage === 'blint' ? app.settings.blintHandsFree : app.settings.handsFreeMode;

  const handleFinalTranscript = useCallback((transcript: string) => {
    const cleaned = transcript.trim();
    if (!cleaned) return;

    // Echo guard: ignore if browser mic captured the assistant's own TTS confirmation
    const recentSpoken = lastSpokenFeedbackRef.current;
    if (
      recentSpoken.text &&
      Date.now() - recentSpoken.at < 1200 &&
      cleaned.toLowerCase() === recentSpoken.text.toLowerCase()
    ) {
      return;
    }

    consecutiveEmptyRetriesRef.current = 0;

    if (customCaptureRef.current) {
      const cb = customCaptureRef.current;
      customCaptureRef.current = null;
      setRecognitionLangOverride(null);
      cb(cleaned);
      return;
    }

    setRecognitionLangOverride(null);
    void executeCommandRef.current(cleaned);
  }, []);

  const voice = useVoiceAssistant({
    voiceEnabled: app.settings.voiceEnabled,
    recognitionLang: effectiveRecognitionLang,
    speechRate: app.settings.speechRate,
    speechPitch: app.settings.speechPitch,
    speechVolume: app.settings.speechVolume,
    interfaceLanguage: app.settings.interfaceLanguage,
    preferredVoiceURI: app.settings.preferredVoiceURI,
    handsFreeMode: effectiveHandsFree,
    allowInterruption: app.settings.allowVoiceInterruption,
    serverTtsConfigured: app.serverTtsConfigured,
    serverTtsProvider: app.serverTtsProvider,
    onFinalTranscript: handleFinalTranscript,
  });

  const clearStoppedIndicatorTimer = useCallback(() => {
    if (stoppedIndicatorTimerRef.current !== null) {
      window.clearTimeout(stoppedIndicatorTimerRef.current);
      stoppedIndicatorTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearStoppedIndicatorTimer();
    };
  }, [clearStoppedIndicatorTimer]);

  const stopPageReading = useCallback(() => {
    const wasActive =
      pageReadingStatusRef.current === 'reading' ||
      pageReadingStatusRef.current === 'paused';
    pageReadingSessionRef.current += 1;
    clearStoppedIndicatorTimer();
    voice.stopSpeaking(wasActive);
    setPageReadingProgress(null);

    if (wasActive) {
      setPageReadingStatus('stopped');
      const stoppedText = translate(app.settings.interfaceLanguage, 'voice.readingStopped');
      setReadingAnnouncement(stoppedText);
      setLastActionLabel(stoppedText);
      stoppedIndicatorTimerRef.current = window.setTimeout(() => {
        if (pageReadingStatusRef.current === 'stopped') {
          setPageReadingStatus('idle');
        }
        stoppedIndicatorTimerRef.current = null;
      }, 2000);
    } else {
      setPageReadingStatus('idle');
    }
  }, [app.settings.interfaceLanguage, clearStoppedIndicatorTimer, voice]);

  const pausePageReading = useCallback(() => {
    voice.pauseSpeaking();
    if (pageReadingStatusRef.current === 'reading') {
      setPageReadingStatus('paused');
      const pausedText = translate(app.settings.interfaceLanguage, 'voice.readingPaused');
      setReadingAnnouncement(pausedText);
      setLastActionLabel(pausedText);
    }
  }, [app.settings.interfaceLanguage, voice]);

  const resumePageReading = useCallback(() => {
    voice.resumeSpeaking();
    if (pageReadingStatusRef.current === 'paused') {
      setPageReadingStatus('reading');
      const readingText = translate(app.settings.interfaceLanguage, 'voice.readingPage');
      setReadingAnnouncement(readingText);
      setLastActionLabel(readingText);
    }
  }, [app.settings.interfaceLanguage, voice]);

  const readCurrentPage = useCallback((): {
    started: boolean;
    segmentCount: number;
    scope?: string;
    reason?: string;
  } => {
    const uiLang = app.settings.interfaceLanguage;
    if (!app.settings.voiceEnabled) {
      const reason = translate(uiLang, 'voice.voiceOff');
      setReadingAnnouncement(reason);
      setLastActionLabel(reason);
      app.showToast(reason, 'warning');
      return { started: false, segmentCount: 0, reason };
    }
    if (!voice.ttsSupported) {
      const reason = translate(uiLang, 'voice.unavailable');
      setReadingAnnouncement(reason);
      setLastActionLabel(reason);
      app.showToast(reason, 'warning');
      return { started: false, segmentCount: 0, reason };
    }

    if (voice.isListening) {
      voice.stopListening();
    }

    clearStoppedIndicatorTimer();
    const extracted = extractPageReadingSegments(
      typeof document !== 'undefined' ? (document as unknown as DomDocumentLike) : null,
      { fallbackLanguage: uiLang }
    );

    if (extracted.isEmpty || extracted.segments.length === 0) {
      const emptyMsg = translate(uiLang, 'voice.readPageEmpty');
      setPageReadingStatus('idle');
      setPageReadingProgress(null);
      setReadingAnnouncement(emptyMsg);
      setLastActionLabel(emptyMsg);
      app.showToast(emptyMsg, 'info');
      return { started: false, segmentCount: 0, scope: extracted.scope, reason: emptyMsg };
    }

    const sessionToken = pageReadingSessionRef.current + 1;
    pageReadingSessionRef.current = sessionToken;
    setPageReadingStatus('reading');
    setPageReadingProgress({ current: 1, total: extracted.segments.length });

    const startMsg = translate(uiLang, 'voice.readingPage');
    setReadingAnnouncement(`${startMsg}.`);
    setLastActionLabel(
      `${startMsg} (${extracted.segments.length} ${extracted.segments.length === 1 ? 'section' : 'sections'})`
    );

    void voice
      .speakSequence(
        extracted.segments.map((seg) => ({
          text: seg.text,
          languageCode: seg.languageCode,
        })),
        {
          messageId: 'page-reader',
          onSegmentStart: ({ index, total }) => {
            if (pageReadingSessionRef.current !== sessionToken) return;
            setPageReadingProgress({ current: index + 1, total });
          },
        }
      )
      .then((tier) => {
        if (pageReadingSessionRef.current !== sessionToken) return;
        setPageReadingStatus('idle');
        setPageReadingProgress(null);
        if (tier === 'offline-fallback') {
          const fallbackMsg = translate(uiLang, 'voice.unavailable');
          setReadingAnnouncement(fallbackMsg);
        }
      })
      .catch(() => {
        if (pageReadingSessionRef.current !== sessionToken) return;
        setPageReadingStatus('idle');
        setPageReadingProgress(null);
      });

    return {
      started: true,
      segmentCount: extracted.segments.length,
      scope: extracted.scope,
    };
  }, [app, clearStoppedIndicatorTimer, voice]);

  // Synchronized stop/pause/resume wrappers so voice commands & buttons share the same state machine
  const stopSpeakingSynced = useCallback(
    (markInterrupted = false) => {
      if (
        pageReadingStatusRef.current === 'reading' ||
        pageReadingStatusRef.current === 'paused'
      ) {
        stopPageReading();
        return;
      }
      voice.stopSpeaking(markInterrupted);
    },
    [stopPageReading, voice]
  );

  const pauseSpeakingSynced = useCallback(() => {
    if (pageReadingStatusRef.current === 'reading') {
      pausePageReading();
      return;
    }
    voice.pauseSpeaking();
  }, [pausePageReading, voice]);

  const resumeSpeakingSynced = useCallback(() => {
    if (pageReadingStatusRef.current === 'paused') {
      resumePageReading();
      return;
    }
    voice.resumeSpeaking();
  }, [resumePageReading, voice]);

  // Auto-stop active page reading cleanly whenever the user navigates to another page
  useEffect(() => {
    if (prevPageRef.current !== app.currentPage) {
      prevPageRef.current = app.currentPage;
      if (
        pageReadingStatusRef.current === 'reading' ||
        pageReadingStatusRef.current === 'paused'
      ) {
        stopPageReading();
      }
    }
  }, [app.currentPage, stopPageReading]);

  // Bounded Hands-Free recovery: never loop infinitely on permission denied or repeated errors
  useEffect(() => {
    if (voice.voiceState === 'permission-required' && effectiveHandsFree) {
      app.updateSettings({ handsFreeMode: false, blintHandsFree: false });
    }
  }, [app, effectiveHandsFree, voice.voiceState]);

  const buildContextSnapshot = useCallback((): VoiceContextSnapshot => {
    const activeConv = app.activeConversation;
    const lastAssistant = activeConv
      ? [...activeConv.messages].reverse().find((m) => m.role === 'assistant') ?? null
      : null;

    const currentQuizQ =
      app.activeQuizTopic && !app.quizFinished
        ? app.activeQuizTopic.quiz[app.quizIndex] ?? null
        : null;

    const quizScoreSummary = app.activeQuizTopic
      ? `${app.quizCorrectCount} out of ${app.activeQuizTopic.quiz.length}`
      : null;

    return {
      currentPage: app.currentPage,
      activeConversation: activeConv,
      conversations: app.conversations,
      activeSubject: app.activeSubject,
      settings: app.settings,
      learningProgress: app.learningProgress,
      isQuizOpen: Boolean(app.activeQuizTopic),
      quizQuestionText: currentQuizQ ? currentQuizQ.question : null,
      quizExplanationText:
        currentQuizQ && app.quizSelectedOption !== null ? currentQuizQ.explanation : null,
      quizScoreSummary,
      pendingConfirmation,
      pendingLanguageClarificationCode,
      lastAssistantReply: lastAssistant?.content ?? lastSpokenFeedback,
      lastAssistantLanguage:
        lastAssistant?.languageCode ?? app.settings.explanationLanguage,
      blintTranscriptOpen: app.blintTranscriptOpen,
      activeLanguageTab: app.languageTab,
      isReadingPage:
        pageReadingStatus === 'reading' || pageReadingStatus === 'paused',
      isPaused: voice.isPaused || pageReadingStatus === 'paused',
    };
  }, [
    app,
    lastSpokenFeedback,
    pageReadingStatus,
    pendingConfirmation,
    pendingLanguageClarificationCode,
    voice.isPaused,
  ]);

  const startListening = useCallback(
    (options?: {
      recognitionLangOverride?: string;
      onCustomCapture?: (transcript: string) => void;
      openPanel?: boolean;
    }) => {
      if (
        pageReadingStatusRef.current === 'reading' ||
        pageReadingStatusRef.current === 'paused'
      ) {
        stopPageReading();
      }
      if (options?.openPanel) {
        setPanelOpen(true);
      }
      if (options?.onCustomCapture) {
        customCaptureRef.current = options.onCustomCapture;
      } else {
        customCaptureRef.current = null;
      }
      if (options?.recognitionLangOverride) {
        setRecognitionLangOverride(options.recognitionLangOverride);
      } else {
        setRecognitionLangOverride(null);
      }
      voice.startListening(options?.recognitionLangOverride);
    },
    [stopPageReading, voice]
  );

  const selectVoiceByGender = useCallback(
    (gender: 'female' | 'male', langCode: string) => {
      const prefix = langCode.split('-')[0].toLowerCase();
      const hints = gender === 'female' ? FEMALE_VOICE_HINTS : MALE_VOICE_HINTS;
      const langVoices = voice.availableVoices.filter((v) =>
        v.lang.toLowerCase().startsWith(prefix)
      );
      const matched = langVoices.find((v) =>
        hints.some((hint) => v.name.toLowerCase().includes(hint))
      );
      if (matched) {
        app.updateSettings({ preferredVoiceURI: matched.voiceURI });
        return { found: true, voiceName: matched.name };
      }
      return { found: false };
    },
    [app, voice.availableVoices]
  );

  const interpretAmbiguousCommand = useCallback(
    async (
      transcript: string,
      snapshot: VoiceContextSnapshot
    ): Promise<VoiceIntent | null> => {
      if (app.serverMode !== 'live' || app.settings.preferLocalDemoMode) {
        return null;
      }
      if (getEndpointCooldownRemainingSeconds('/api/voice/interpret') > 0) {
        return null;
      }
      try {
        const res = await apiClient.interpretVoiceCommand(
          {
            transcript,
            currentPage: snapshot.currentPage,
            interfaceLanguage: snapshot.settings.interfaceLanguage,
            explanationLanguage: snapshot.settings.explanationLanguage,
            hasActiveConversation: Boolean(
              snapshot.activeConversation && snapshot.activeConversation.messages.length > 0
            ),
            isReadingPage: snapshot.isReadingPage,
          },
          { interfaceLanguage: snapshot.settings.interfaceLanguage }
        );
        if (!res.available || !res.intent || res.intent.confidence < 0.65) {
          return null;
        }
        const parsed = res.intent;
        switch (parsed.kind) {
          case 'read_page':
            return { category: 'audio', priority: 2, confidence: parsed.confidence, action: { type: 'read_page' } };
          case 'stop_reading':
            return { category: 'audio', priority: 1, confidence: parsed.confidence, action: { type: 'stop_speaking' } };
          case 'pause_reading':
            return { category: 'audio', priority: 2, confidence: parsed.confidence, action: { type: 'pause' } };
          case 'resume_reading':
            return { category: 'audio', priority: 2, confidence: parsed.confidence, action: { type: 'resume' } };
          case 'repeat_last':
            return { category: 'audio', priority: 2, confidence: parsed.confidence, action: { type: 'repeat' } };
          case 'report_progress':
            return {
              category: 'progress',
              priority: 4,
              confidence: parsed.confidence,
              action: {
                type: 'report_progress',
                responseLanguage: parsed.languageCode ?? snapshot.settings.interfaceLanguage,
              },
            };
          case 'navigate':
            if (parsed.page) {
              return {
                category: 'navigation',
                priority: 4,
                confidence: parsed.confidence,
                action: { type: 'navigate', page: parsed.page },
              };
            }
            return null;
          case 'set_explanation_language':
            if (parsed.languageCode) {
              return {
                category: 'settings',
                priority: 5,
                confidence: parsed.confidence,
                action: { type: 'explanation_language', languageCode: parsed.languageCode },
              };
            }
            return null;
          case 'set_interface_language':
            if (parsed.languageCode) {
              return {
                category: 'settings',
                priority: 5,
                confidence: parsed.confidence,
                action: { type: 'interface_language', languageCode: parsed.languageCode },
              };
            }
            return null;
          case 'set_tutor_voice_language':
            if (parsed.languageCode) {
              return {
                category: 'settings',
                priority: 5,
                confidence: parsed.confidence,
                action: { type: 'tutor_voice_language', languageCode: parsed.languageCode },
              };
            }
            return null;
          case 'simpler_explanation':
            return {
              category: 'learning',
              priority: 7,
              confidence: parsed.confidence,
              action: {
                type: 'ask_tutor',
                prompt: parsed.prompt?.trim() || 'Please explain that more simply.',
                isFollowUp: true,
              },
            };
          case 'ask_tutor':
            return {
              category: 'learning',
              priority: 7,
              confidence: parsed.confidence,
              action: {
                type: 'ask_tutor',
                prompt: parsed.prompt?.trim() || transcript,
                explanationLanguageOverride: parsed.languageCode,
                targetMode: snapshot.currentPage === 'blint' ? 'blint' : 'tutor',
              },
            };
          default:
            return null;
        }
      } catch {
        return null;
      }
    },
    [app.serverMode, app.settings.preferLocalDemoMode]
  );

  const buildExecutorDeps = useCallback((): CommandExecutorDeps => {
    const targetLangCode =
      app.settings.learningLanguage ??
      (app.settings.explanationLanguage === 'en-US' ? 'ta-IN' : 'en-US');
    const pack =
      LANGUAGE_PRACTICE_PACKS[targetLangCode] ?? LANGUAGE_PRACTICE_PACKS['en-US'];

    return {
      navigate: app.navigate,
      goBack: app.goBack,
      goForward: app.goForward,
      setSettingsSection: app.setSettingsSection,
      closeVoicePanel: () => setPanelOpen(false),

      updateSettings: app.updateSettings,
      stopSpeaking: stopSpeakingSynced,
      pauseSpeaking: pauseSpeakingSynced,
      resumeSpeaking: resumeSpeakingSynced,
      startListening: () => startListening(),
      stopListening: voice.stopListening,
      speakText: voice.speakText,
      readCurrentPage,
      interpretAmbiguousCommand,
      testVoice: (langCode: string) => voice.testVoice(langCode),
      hasNativeVoiceFor: voice.hasNativeVoiceFor,
      selectVoiceByGender,

      setActiveSubject: app.setActiveSubject,
      startNewConversation: app.startNewConversation,
      resumeConversation: app.resumeConversation,
      sendTutorMessage: app.sendTutorMessage,
      renameConversation: app.renameConversation,
      toggleBookmarkConversation: app.toggleBookmarkConversation,
      deleteConversation: app.deleteConversation,
      clearAllConversations: app.clearAllConversations,
      saveConcept: app.saveConcept,
      removeConcept: app.removeConcept,
      resetLearningProgress: app.resetLearningProgress,
      resetSettings: app.resetSettings,
      setHistorySearchQuery: app.setHistorySearchQuery,

      setExploreSubject: app.setExploreSubject,
      setExploreDifficulty: app.setExploreDifficulty,
      setExploreQuery: app.setExploreQuery,
      openExploreQuizBySubject: app.openExploreQuizBySubject,
      answerExploreQuiz: app.answerExploreQuiz,
      nextExploreQuizQuestion: app.nextExploreQuizQuestion,
      restartExploreQuiz: app.restartExploreQuiz,
      closeExploreQuiz: app.closeExploreQuiz,

      setLanguageTab: app.setLanguageTab,
      playCurrentLanguagePhrase: () => {
        const idx = app.activePhraseIndex % pack.phrases.length;
        const phrase = pack.phrases[idx];
        if (!phrase) return null;
        voice.speakText(phrase.targetPhrase, targetLangCode, phrase.id);
        app.recordPhrasePracticed(targetLangCode);
        return { phrase: phrase.targetPhrase, langCode: targetLangCode };
      },
      advanceLanguagePhrase: () => {
        const nextIdx = (app.activePhraseIndex + 1) % pack.phrases.length;
        app.setActivePhraseIndex(nextIdx);
        const phrase = pack.phrases[nextIdx];
        if (!phrase) return null;
        voice.speakText(phrase.targetPhrase, targetLangCode, phrase.id);
        app.recordPhrasePracticed(targetLangCode);
        return { phrase: phrase.targetPhrase, langCode: targetLangCode };
      },
      startLanguagePronunciationCheck: () => {
        if (!voice.sttSupported || !app.settings.voiceEnabled) return false;
        const idx = app.activePhraseIndex % pack.phrases.length;
        const phrase = pack.phrases[idx];
        startListening({
          recognitionLangOverride: targetLangCode,
          onCustomCapture: (spoken) => {
            app.recordPhrasePracticed(targetLangCode);
            setLastTranscript(spoken);
            setLastActionLabel(`Heard pronunciation: "${spoken}"`);
            app.showToast(
              phrase
                ? `Heard "${spoken}" for "${phrase.targetPhrase}".`
                : `Pronunciation attempt recorded: "${spoken}".`,
              'success'
            );
          },
        });
        return true;
      },
      startLanguageRolePlay: (languageCode, scenarioId) => {
        const chosenCode = languageCode ?? targetLangCode;
        const chosenLang = getLanguageOption(chosenCode);
        const explainLang = getLanguageOption(app.settings.explanationLanguage);
        const scenario =
          LANGUAGE_SCENARIOS.find((s) => s.id === scenarioId) ?? LANGUAGE_SCENARIOS[0];
        return {
          title: scenario.title,
          targetLangName: chosenLang.name,
          prompt: scenario.promptTemplate(chosenLang.name, explainLang.name),
        };
      },

      setBlintTranscriptOpen: app.setBlintTranscriptOpen,
      setBlintSessionFocus: app.setBlintSessionFocus,

      computeStreakDays: computeCurrentStreak,
      getTodayDateKey,
      showToast: app.showToast,
    };
  }, [
    app,
    interpretAmbiguousCommand,
    pauseSpeakingSynced,
    readCurrentPage,
    resumeSpeakingSynced,
    selectVoiceByGender,
    startListening,
    stopSpeakingSynced,
    voice,
  ]);

  const executeVoiceCommand = useCallback(
    async (transcript: string): Promise<VoiceCommandResult> => {
      const cleaned = transcript.trim();
      if (!cleaned) {
        return { executed: false, statusLabel: 'No speech detected.' };
      }

      setLastTranscript(cleaned);
      setIsProcessingCommand(true);
      setExecutingLabel('Understanding your command...');

      try {
        const snapshot = buildContextSnapshot();
        const deps = buildExecutorDeps();
        const { result } = await engineRef.current.execute(cleaned, snapshot, deps);

        setExecutingLabel(result.statusLabel);
        setLastActionLabel(result.statusLabel);

        if (result.confirmationRequest) {
          setPendingConfirmation(result.confirmationRequest);
          setPanelOpen(true);
        } else if (result.clearConfirmation) {
          setPendingConfirmation(null);
        }

        if (result.pendingLanguageClarificationCode !== undefined) {
          setPendingLanguageClarificationCode(result.pendingLanguageClarificationCode);
        }

        if (result.shouldKeepPanelOpen) {
          setPanelOpen(true);
        }

        if (
          result.spokenResponse &&
          result.speakConfirm &&
          !result.skipPostReplySpeech
        ) {
          setLastSpokenFeedback(result.spokenResponse);
          if (
            app.settings.voiceEnabled &&
            app.settings.voiceConfirmationsEnabled &&
            voice.ttsSupported
          ) {
            const confirmLang = result.spokenLanguageCode ?? 'en-US';
            lastSpokenFeedbackRef.current = {
              text: result.spokenResponse,
              at: Date.now(),
            };
            const shouldContinueHandsFree =
              effectiveHandsFree && !result.confirmationRequest;
            // Route confirmation directly through the 4-tier VoiceEngine without corrupting language
            voice.speakText(result.spokenResponse, confirmLang, undefined, {
              resumeHandsFreeAfter: shouldContinueHandsFree,
            });
          }
        }

        return result;
      } finally {
        setIsProcessingCommand(false);
        window.setTimeout(() => {
          setExecutingLabel(null);
        }, 1200);
      }
    },
    [
      app.settings.voiceConfirmationsEnabled,
      app.settings.voiceEnabled,
      buildContextSnapshot,
      buildExecutorDeps,
      effectiveHandsFree,
      voice,
    ]
  );

  executeCommandRef.current = executeVoiceCommand;

  const confirmPendingAction = useCallback(async () => {
    if (!pendingConfirmation) return;
    await executeVoiceCommand('confirm');
  }, [executeVoiceCommand, pendingConfirmation]);

  const cancelPendingAction = useCallback(() => {
    setPendingConfirmation(null);
    setPendingLanguageClarificationCode(null);
    setLastActionLabel('Action cancelled.');
    stopSpeakingSynced(false);
  }, [stopSpeakingSynced]);

  // Ref-stabilized global event handlers (attached once, never churn on state updates)
  const globalHandlersRef = useRef({
    isListening: false,
    isSpeaking: false,
    isReadingPage: false,
    pendingConfirmation: null as ConfirmationRequest | null,
    panelOpen: false,
    stopListening: () => {},
    stopSpeakingSynced: (_markInterrupted?: boolean) => {},
    cancelPendingAction: () => {},
    startListening: (_options?: { openPanel?: boolean }) => {},
    readCurrentPage: () => ({ started: false, segmentCount: 0 }),
    stopPageReading: () => {},
  });

  globalHandlersRef.current = {
    isListening: voice.isListening,
    isSpeaking: voice.isSpeaking,
    isReadingPage: pageReadingStatus === 'reading' || pageReadingStatus === 'paused',
    pendingConfirmation,
    panelOpen,
    stopListening: voice.stopListening,
    stopSpeakingSynced,
    cancelPendingAction,
    startListening,
    readCurrentPage,
    stopPageReading,
  };

  // Cleanly stop active microphone when browser tab becomes inactive
  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'hidden' && globalHandlersRef.current.isListening) {
        globalHandlersRef.current.stopListening();
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => document.removeEventListener('visibilitychange', handleVisibilityChange);
  }, []);

  // Global keyboard accessibility:
  // - Escape stops listening / page reading / speaking or cancels confirmation / closes panel
  // - Alt+M toggles listening when focus is not inside a text input
  // - Alt+R starts or stops "Read This Page" when focus is not inside a text input
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const h = globalHandlersRef.current;

      if (event.key === 'Escape') {
        if (h.isListening) {
          h.stopListening();
        } else if (h.isReadingPage) {
          h.stopPageReading();
        } else if (h.isSpeaking) {
          h.stopSpeakingSynced(true);
        } else if (h.pendingConfirmation) {
          h.cancelPendingAction();
        } else if (h.panelOpen) {
          setPanelOpen(false);
        }
        return;
      }

      const tag = (event.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

      if (event.altKey && event.key.toLowerCase() === 'm') {
        event.preventDefault();
        if (h.isListening) {
          h.stopListening();
        } else {
          h.startListening({ openPanel: true });
        }
        return;
      }

      if (event.altKey && event.key.toLowerCase() === 'r') {
        event.preventDefault();
        if (h.isReadingPage) {
          h.stopPageReading();
        } else {
          h.readCurrentPage();
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Deterministic 10-state Global Voice State Machine
  const globalVoiceState: GlobalVoiceState = useMemo(() => {
    if (!voice.sttSupported && !voice.ttsSupported) return 'unsupported';
    if (voice.voiceState === 'permission-required') return 'permission-denied';
    if (voice.voiceState === 'error') return 'error';
    if (voice.isListening) return 'listening';
    if (isProcessingCommand || app.isSending) return 'processing';
    if (executingLabel) return 'executing';
    if (voice.isPaused || pageReadingStatus === 'paused') return 'paused';
    if (voice.isSpeaking || pageReadingStatus === 'reading') return 'speaking';
    if (!voice.sttSupported) return 'unsupported';
    if (app.settings.voiceEnabled) return 'ready';
    return 'idle';
  }, [
    app.isSending,
    app.settings.voiceEnabled,
    executingLabel,
    isProcessingCommand,
    pageReadingStatus,
    voice.isListening,
    voice.isPaused,
    voice.isSpeaking,
    voice.sttSupported,
    voice.ttsSupported,
    voice.voiceState,
  ]);

  const suggestedCommands = useMemo(
    () => getSuggestedCommandsForPage(buildContextSnapshot()),
    [buildContextSnapshot]
  );

  const value: VoiceAssistantContextValue = {
    sttSupported: voice.sttSupported,
    ttsSupported: voice.ttsSupported,
    globalVoiceState,
    legacyVoiceState: voice.voiceState,
    isListening: voice.isListening,
    isSpeaking: voice.isSpeaking,
    isPaused: voice.isPaused,
    isLoadingAudio: voice.isLoadingAudio,
    isProcessingCommand,
    speakingMessageId: voice.speakingMessageId,
    activePlaybackTier: voice.activePlaybackTier,
    activeProviderLabel: voice.activeProviderLabel,
    interimTranscript: voice.interimTranscript,
    lastTranscript,
    lastActionLabel: executingLabel ?? lastActionLabel,
    lastSpokenFeedback,
    voiceNotice: voice.voiceNotice,
    voiceWarning: voice.voiceWarning,
    availableVoices: voice.availableVoices,
    hasNativeVoiceFor: voice.hasNativeVoiceFor,
    getVoiceDiagnostics: voice.getVoiceDiagnostics,
    pageReadingStatus,
    pageReadingProgress,
    readingAnnouncement,
    readCurrentPage,
    pausePageReading,
    resumePageReading,
    stopPageReading,
    panelOpen,
    setPanelOpen,
    togglePanel: () => setPanelOpen((prev) => !prev),
    pendingConfirmation,
    confirmPendingAction,
    cancelPendingAction,
    suggestedCommands,
    startListening,
    stopListening: voice.stopListening,
    executeVoiceCommand,
    speakText: voice.speakText,
    replayLastSpoken: voice.replayLastSpoken,
    pauseSpeaking: pauseSpeakingSynced,
    resumeSpeaking: resumeSpeakingSynced,
    stopSpeaking: stopSpeakingSynced,
    testVoice: voice.testVoice,
    clearVoiceNotice: voice.clearVoiceNotice,
    setProcessingState: voice.setProcessingState,
  };

  return (
    <VoiceAssistantContext.Provider value={value}>
      {children}
    </VoiceAssistantContext.Provider>
  );
}

export function useGlobalVoice(): VoiceAssistantContextValue {
  const ctx = useContext(VoiceAssistantContext);
  if (!ctx) {
    throw new Error('useGlobalVoice must be used inside VoiceAssistantProvider');
  }
  return ctx;
}
