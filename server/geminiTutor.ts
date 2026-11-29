import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import {
  detectRequestedLanguageInText,
  findLanguageByCode,
  type DifficultyLevel,
  type ExplanationLength,
  type ResponseFormat,
  type SubjectId,
  type TeachingStyle,
  type TutorModeContext,
  type TutorPersonality,
} from './languages.ts';
import type { TutorReplyResult, TutorRequestInput } from './demoTutor.ts';

const GEMINI_MODEL = 'gemini-4-hydrogen';
const REQUEST_TIMEOUT_MS = 25_000;

export function isGeminiConfigured(): boolean {
  const key = process.env.GEMINI_API_KEY?.trim();
  if (!key) return false;
  if (key === 'MY_GEMINI_API_KEY' || key === 'your_gemini_api_key_here') {
    return false;
  }
  return key.length > 10;
}

function createGeminiClient(): GoogleGenAI {
  return new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY?.trim(),
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function buildSystemInstruction(params: {
  explanationLangName: string;
  explanationNativeName: string;
  learningLangName: string | null;
  subject: SubjectId;
  personality: TutorPersonality;
  teachingStyle: TeachingStyle;
  explanationLength: ExplanationLength;
  difficulty: DifficultyLevel;
  responseFormat: ResponseFormat;
  modeContext: TutorModeContext;
  sessionFocus?: string;
}): string {
  const lengthGuide: Record<ExplanationLength, string> = {
    concise: 'Keep responses brief and crisp: 2 to 4 clear sentences (around 45-75 words) ideal for quick voice listening.',
    balanced: 'Keep responses clear and comfortable for listening: 2 to 3 short paragraphs (around 75-140 words).',
    detailed: 'Provide a thorough yet clear explanation (around 140-220 words) with an example and clear takeaway.',
  };

  const personalityGuide: Record<TutorPersonality, string> = {
    friendly: 'Use a warm, approachable, supportive tone like a helpful peer mentor.',
    calm: 'Use a calm, steady, reassuring tone that reduces study stress.',
    encouraging: 'Gently encourage curiosity and effort without sounding artificial or overly bubbly.',
    curious: 'Respond with genuine intellectual curiosity and invite the learner to wonder why things work.',
    socratic: 'Guide understanding by explaining the core point briefly and asking one thoughtful follow-up question to check intuition.',
    direct: 'Be clear, crisp, and straight to the point with zero fluff.',
    playful: 'Use light, relatable everyday analogies and lively clarity while staying respectful and mature.',
  };

  const styleGuide: Record<TeachingStyle, string> = {
    conversational: 'Teach naturally through smooth dialogue.',
    'step-by-step': 'Break concepts into numbered, easy-to-follow logical steps.',
    'analogy-first': 'Start with a vivid everyday analogy before connecting it to the formal idea.',
    socratic: 'Offer a clear hint or core insight, then pose one short guiding question for the learner.',
  };

  const difficultyGuide: Record<DifficultyLevel, string> = {
    beginner: 'Use everyday vocabulary and avoid unexplained jargon.',
    intermediate: 'Include proper terminology with clear explanations and practical examples.',
    advanced: 'Provide deeper conceptual nuance, mechanisms, and edge cases while staying clear for voice.',
  };

  const modeNotes: Record<TutorModeContext, string> = {
    tutor: 'You are in standard Speak2Learn AI Tutor mode.',
    blint:
      'You are in Blint Mode—an immersive, distraction-free voice-first learning studio. Make your reply extra conversational, smooth to listen to out loud, and invite interactive back-and-forth (such as asking a quick check-in question or offering a hint).',
    'language-practice':
      'You are in the Language Learning Center. Help the learner practice natural phrasing, pronunciation tips, vocabulary meanings, and gentle corrections.',
  };

  const subjectContext =
    params.subject === 'any'
      ? 'Welcome any academic, technology, career, language, or everyday conversational question.'
      : `The learner currently selected "${params.subject}" as an optional topic focus, but still answer any unrelated or casual follow-up naturally.`;

  const learningLangContext = params.learningLangName
    ? `The learner is practicing ${params.learningLangName}. Present examples, vocabulary, and phonetic pronunciation cues in ${params.learningLangName}, while explaining meanings and grammar in ${params.explanationLangName} (${params.explanationNativeName}).`
    : `Respond and explain clearly in ${params.explanationLangName} (${params.explanationNativeName}).`;

  const formatGuide =
    params.responseFormat === 'structured'
      ? 'Use short numbered lines or clear short paragraphs without heavy markdown symbols.'
      : 'Write in clean natural spoken prose without raw markdown symbols like ** or ###.';

  const focusNote = params.sessionFocus?.trim()
    ? `Current session focus set by the learner: "${params.sessionFocus.trim()}".`
    : '';

  return [
    'You are Speak2Learn, a voice-first multilingual AI learning companion.',
    modeNotes[params.modeContext],
    learningLangContext,
    subjectContext,
    focusNote,
    `Personality: ${personalityGuide[params.personality]}`,
    `Teaching style: ${styleGuide[params.teachingStyle]}`,
    `Level: ${difficultyGuide[params.difficulty]}`,
    `Length: ${lengthGuide[params.explanationLength]}`,
    `Format: ${formatGuide}`,
    'Core conversational rules:',
    '- Respond naturally to greetings, casual conversation, topic changes, requests for simpler analogies, examples, summaries, comparisons, practice questions, or mid-conversation language switches.',
    '- Never force the learner to pick a subject before answering.',
    '- Avoid raw markdown clutter (asterisks, hash headers, code fences unless asked for code) so text-to-speech sounds smooth.',
  ]
    .filter(Boolean)
    .join('\n');
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error('AI tutor request timed out. Please try again.'));
    }, timeoutMs);

    promise
      .then((value) => {
        clearTimeout(timer);
        resolve(value);
      })
      .catch((error: unknown) => {
        clearTimeout(timer);
        reject(error);
      });
  });
}

function cleanSpeechFriendlyText(text: string): string {
  return text
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/^#{1,6}\s+/gm, '')
    .trim();
}

function buildFollowUpsForLanguage(shortCode: string, modeContext: TutorModeContext): string[] {
  if (modeContext === 'blint') {
    const blintMap: Record<string, string[]> = {
      en: ['Ask me a quick question', 'Give me a simpler analogy', 'Give me a real-life example'],
      ta: ['என்னிடம் ஒரு கேள்வி கேளுங்கள்', 'இன்னும் எளிமையாக விளக்குங்கள்', 'ஒரு உதாரணம் கொடுங்கள்'],
      hi: ['मुझसे एक सवाल पूछें', 'और सरल उदाहरण दें', 'इसे फिर से संक्षेप में समझाएँ'],
      es: ['Hazme una pregunta rápida', 'Dame una analogía más simple', 'Dame un ejemplo real'],
      fr: ['Pose-moi une question rapide', 'Donne une analogie simple', 'Donne un exemple concret'],
      de: ['Stell mir eine kurze Frage', 'Gib mir einen einfachen Vergleich', 'Gib mir ein Beispiel'],
      ja: ['確認の質問をしてください', 'もっと簡単なたとえで教えて', '身近な例を教えてください'],
      ar: ['اسألني سؤالاً سريعاً', 'أعطني تشبيهاً أبسط', 'أعطني مثالاً واقعياً'],
    };
    return blintMap[shortCode] ?? blintMap.en;
  }

  const map: Record<string, string[]> = {
    en: ['Give me a real-life example', 'Explain it more simply', 'Quiz me on this'],
    ta: ['ஒரு எளிய உதாரணம் கொடுங்கள்', 'இன்னும் எளிமையாக விளக்குங்கள்', 'அடுத்து என்ன கற்கலாம்?'],
    hi: ['एक आसान उदाहरण दें', 'इसे और सरल भाषा में समझाएँ', 'इस पर एक छोटा सवाल पूछें'],
    es: ['Dame un ejemplo sencillo', 'Explícalo más simple', 'Hazme una pregunta de práctica'],
    fr: ['Donne-moi un exemple simple', 'Explique plus simplement', 'Pose-moi une question'],
    de: ['Gib mir ein einfaches Beispiel', 'Erkläre es noch einfacher', 'Stell mir eine Übungsfrage'],
    ja: ['身近な例を教えてください', 'もっと簡単に説明してください', 'クイズを出してください'],
    ar: ['أعطني مثالاً بسيطاً', 'اشرح ذلك بطريقة أبسط', 'اختبرني بسؤال قصير'],
  };
  return map[shortCode] ?? map.en;
}

export async function generateLiveGeminiReply(
  input: TutorRequestInput
): Promise<TutorReplyResult> {
  const requestedLang = detectRequestedLanguageInText(input.message);
  const activeLang = requestedLang ?? findLanguageByCode(input.explanationLanguage);
  const learningLang = input.learningLanguage
    ? findLanguageByCode(input.learningLanguage)
    : null;

  const modeContext: TutorModeContext = input.modeContext ?? 'tutor';
  const ai = createGeminiClient();
  const systemInstruction = buildSystemInstruction({
    explanationLangName: activeLang.name,
    explanationNativeName: activeLang.nativeName,
    learningLangName:
      learningLang && learningLang.code !== activeLang.code ? learningLang.name : null,
    subject: input.subject,
    personality: input.personality ?? 'friendly',
    teachingStyle: input.teachingStyle ?? 'conversational',
    explanationLength: input.explanationLength ?? 'balanced',
    difficulty: input.difficulty ?? 'beginner',
    responseFormat: input.responseFormat ?? 'prose',
    modeContext,
    sessionFocus: input.sessionFocus,
  });

  const recentHistory = input.history.slice(-14).map((turn) => ({
    role: turn.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: turn.content }],
  }));

  const contents = [
    ...recentHistory,
    {
      role: 'user',
      parts: [{ text: input.message.trim() }],
    },
  ];

  let lastError: unknown;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const response = await withTimeout(
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents,
          config: {
            systemInstruction,
            thinkingConfig: {
              thinkingLevel: ThinkingLevel.LOW,
            },
          },
        }),
        REQUEST_TIMEOUT_MS
      );

      const rawText = response.text?.trim();
      if (!rawText) {
        throw new Error('The AI tutor returned an empty response.');
      }

      return {
        reply: cleanSpeechFriendlyText(rawText),
        mode: 'live',
        model: GEMINI_MODEL,
        responseLanguage: activeLang.code,
        detectedTopic: null,
        suggestedFollowUps: buildFollowUpsForLanguage(activeLang.shortCode, modeContext),
      };
    } catch (error: unknown) {
      lastError = error;
      const errMessage = error instanceof Error ? error.message : String(error);
      const isTransient = /503|500|429|timeout|network|ECONNRESET/i.test(errMessage);
      if (!isTransient || attempt === 1) {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Unable to reach the Gemini AI service.');
}
