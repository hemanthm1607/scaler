import { getLanguageOption } from '../data/languages.ts';

export type PageSegmentKind =
  | 'heading'
  | 'paragraph'
  | 'card'
  | 'button'
  | 'form'
  | 'status'
  | 'list'
  | 'text';

export interface PageSpeechSegment {
  text: string;
  languageCode: string;
  kind: PageSegmentKind;
}

export interface PageReadingResult {
  segments: PageSpeechSegment[];
  fullText: string;
  languagesDetected: string[];
  scope: 'dialog' | 'main' | 'document';
  isEmpty: boolean;
}

export interface ExtractPageOptions {
  fallbackLanguage?: string;
  includeGlobalNav?: boolean;
  maxSegments?: number;
}

/**
 * Duck-typed DOM interfaces so page extraction works identically in real browsers
 * and in Node.js unit tests without external DOM dependencies.
 */
export interface DomNodeLike {
  nodeType: number;
  nodeValue?: string | null;
  textContent?: string | null;
  childNodes?: ArrayLike<DomNodeLike>;
  parentElement?: DomElementLike | null;
}

export interface DomElementLike extends DomNodeLike {
  tagName: string;
  id?: string;
  className?: string | { baseVal?: string };
  hidden?: boolean;
  disabled?: boolean;
  checked?: boolean;
  value?: string;
  placeholder?: string;
  type?: string;
  selectedIndex?: number;
  options?: ArrayLike<{ text?: string; value?: string }>;
  getAttribute: (name: string) => string | null;
  querySelector?: (selector: string) => DomElementLike | null;
  querySelectorAll?: (selector: string) => ArrayLike<DomElementLike>;
  closest?: (selector: string) => DomElementLike | null;
}

export interface DomDocumentLike {
  title?: string;
  documentElement?: DomElementLike | null;
  body?: DomElementLike | null;
  getElementById?: (id: string) => DomElementLike | null;
  querySelector?: (selector: string) => DomElementLike | null;
  querySelectorAll?: (selector: string) => ArrayLike<DomElementLike>;
}

const ELEMENT_NODE = 1;
const TEXT_NODE = 3;

const SKIP_TAGS = new Set([
  'SCRIPT',
  'STYLE',
  'NOSCRIPT',
  'TEMPLATE',
  'SVG',
  'PATH',
  'CANVAS',
  'IFRAME',
  'HEAD',
  'META',
  'LINK',
  'BR',
  'HR',
  'IMG',
  'AUDIO',
  'VIDEO',
  'SOURCE',
  'TRACK',
]);

const HEADING_TAGS = new Set(['H1', 'H2', 'H3', 'H4', 'H5', 'H6']);
const FORM_CONTROL_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);
const INTERACTIVE_TAGS = new Set(['BUTTON', 'A']);

const SHORT_TO_BCP47: Record<string, string> = {
  en: 'en-US',
  ta: 'ta-IN',
  hi: 'hi-IN',
  es: 'es-ES',
  fr: 'fr-FR',
  de: 'de-DE',
  ja: 'ja-JP',
  ar: 'ar-SA',
};

const SCRIPT_PATTERNS: Array<{ code: string; regex: RegExp }> = [
  { code: 'ta-IN', regex: /[\u0B80-\u0BFF]/g },
  { code: 'hi-IN', regex: /[\u0900-\u097F]/g },
  { code: 'ja-JP', regex: /[\u3040-\u30FF\u4E00-\u9FAF]/g },
  { code: 'ar-SA', regex: /[\u0600-\u06FF]/g },
];

export function normalizePageLanguageTag(raw: string | null | undefined): string | null {
  if (!raw || typeof raw !== 'string') return null;
  const cleaned = raw.trim().replace(/_/g, '-');
  if (!cleaned) return null;
  const short = cleaned.split('-')[0]?.toLowerCase() ?? '';
  if (short in SHORT_TO_BCP47) {
    return SHORT_TO_BCP47[short];
  }
  return null;
}

/**
 * Detects the best spoken BCP-47 language code for a text segment.
 * - Non-Latin Unicode scripts (Tamil, Hindi, Japanese, Arabic) take precedence over
 *   generic Latin fallbacks so multilingual pages never force Tamil into an English voice.
 * - Explicit element/section `lang` attributes take precedence for Latin-script languages
 *   (Spanish, French, German, English) or when scripts align.
 */
export function detectTextLanguage(
  text: string,
  explicitSectionLang?: string | null,
  fallbackLanguage = 'en-US'
): string {
  const normalizedFallback = normalizePageLanguageTag(fallbackLanguage) ?? 'en-US';
  const normalizedExplicit = normalizePageLanguageTag(explicitSectionLang);

  // Count characters belonging to distinct non-Latin scripts
  let bestScriptCode: string | null = null;
  let bestScriptCount = 0;
  for (const { code, regex } of SCRIPT_PATTERNS) {
    const matches = text.match(regex);
    const count = matches ? matches.length : 0;
    if (count > bestScriptCount) {
      bestScriptCount = count;
      bestScriptCode = code;
    }
  }

  const latinCount = (text.match(/[A-Za-zÀ-ÖØ-öø-ÿ]/g) ?? []).length;

  // Dominant non-Latin script wins automatically
  if (bestScriptCode && bestScriptCount >= 2 && bestScriptCount >= latinCount * 0.35) {
    return bestScriptCode;
  }

  // If explicit section lang is set (e.g. lang="es-ES" or lang="fr-FR" or lang="ta-IN"), honor it
  if (normalizedExplicit) {
    // If text is purely Latin letters and explicit lang is a non-Latin tag inherited from UI,
    // keep English for English words only when fallback isn't that explicit tag — otherwise honor explicit.
    return normalizedExplicit;
  }

  // If there is any non-Latin script and almost no Latin letters, pick that script
  if (bestScriptCode && bestScriptCount >= 1 && latinCount === 0) {
    return bestScriptCode;
  }

  // Lightweight Latin-language diacritic cues when no explicit lang tag is present
  if (/[ñ¿¡áéíóúü]/i.test(text) && /\b(?:el|la|los|las|de|que|por|para|con|cómo|qué)\b/i.test(text)) {
    return 'es-ES';
  }
  if (/[çœæàâéèêëîïôùûü]/i.test(text) && /\b(?:le|la|les|des|est|pour|avec|vous|bonjour)\b/i.test(text)) {
    return 'fr-FR';
  }
  if (/[äöüß]/i.test(text) && /\b(?:der|die|das|und|ist|für|mit|nicht)\b/i.test(text)) {
    return 'de-DE';
  }

  // If the text is purely Latin words (zero non-Latin script characters) and the page fallback
  // is a non-Latin language (e.g., Tamil UI containing English card titles/buttons),
  // classify it as English so it uses fast local browser speech instead of burning Tamil TTS quota.
  const NON_LATIN_FALLBACKS = new Set(['ta-IN', 'hi-IN', 'ja-JP', 'ar-SA']);
  if (bestScriptCount === 0 && latinCount >= 3 && NON_LATIN_FALLBACKS.has(normalizedFallback)) {
    return 'en-US';
  }

  return normalizedFallback;
}

function cleanText(raw: string): string {
  return raw
    .normalize('NFC')
    .replace(/\u200B|\u200C|\u200D|\uFEFF/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function isMeaningfulText(text: string): boolean {
  if (!text) return false;
  // Require at least one Unicode letter or number (skip pure punctuation / decorative bullets / icons)
  return /[\p{L}\p{N}]/u.test(text);
}

/**
 * Splits a block containing multiple sentences of different scripts (e.g., Tamil + English)
 * into clean language-tagged speech segments so TTS switches voices accurately.
 */
export function splitMultilingualBlock(
  text: string,
  kind: PageSegmentKind,
  explicitSectionLang?: string | null,
  fallbackLanguage = 'en-US'
): PageSpeechSegment[] {
  const cleaned = cleanText(text);
  if (!isMeaningfulText(cleaned)) return [];

  // Split by sentence/clause separators first to preserve natural prosody across languages
  const parts = cleaned
    .split(/(?<=[.!?।。؟])\s+|\s+[·•|—]\s+/)
    .map((p) => cleanText(p))
    .filter(isMeaningfulText);

  if (parts.length === 0) return [];

  const rawSegments: PageSpeechSegment[] = [];
  for (const part of parts) {
    const lang = detectTextLanguage(part, explicitSectionLang, fallbackLanguage);
    const prev = rawSegments[rawSegments.length - 1];
    // Merge adjacent small clauses of the same language to avoid choppy speech
    if (
      prev &&
      prev.languageCode === lang &&
      prev.kind === kind &&
      prev.text.length + part.length + 2 <= 220
    ) {
      const separator = /[.!?।。؟:]$/.test(prev.text) ? ' ' : '. ';
      prev.text = `${prev.text}${separator}${part}`;
    } else {
      rawSegments.push({ text: part, languageCode: lang, kind });
    }
  }

  return rawSegments;
}

function isElementHidden(el: DomElementLike): boolean {
  if (el.hidden) return true;
  if (el.getAttribute('aria-hidden') === 'true') return true;
  if (el.getAttribute('data-page-reader-ignore') === 'true') return true;
  if (el.getAttribute('hidden') !== null) return true;

  const styleAttr = el.getAttribute('style') ?? '';
  if (/display\s*:\s*none/i.test(styleAttr) || /visibility\s*:\s*hidden/i.test(styleAttr)) {
    return true;
  }

  // Respect Tailwind/CSS hidden class without hiding sr-only accessible text
  const classStr =
    typeof el.className === 'string'
      ? el.className
      : el.className?.baseVal ?? el.getAttribute('class') ?? '';
  if (/(?:^|\s)hidden(?:\s|$)/.test(classStr) && !/(?:^|\s)sr-only(?:\s|$)/.test(classStr)) {
    // Only trust class="hidden" when computedStyle isn't available or confirms display:none
    if (typeof window === 'undefined' || typeof window.getComputedStyle !== 'function') {
      return true;
    }
  }

  if (
    typeof window !== 'undefined' &&
    typeof window.getComputedStyle === 'function' &&
    typeof Element !== 'undefined' &&
    el instanceof Element
  ) {
    try {
      const style = window.getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden') {
        return true;
      }
    } catch {
      // Ignore detached element style lookup errors
    }
  }

  return false;
}

function getEffectiveSectionLang(el: DomElementLike | null, inheritedLang: string | null): string | null {
  if (!el) return inheritedLang;
  const tag = el.tagName?.toUpperCase();
  // Ignore document-level <html> / <body> lang as a hard override so script detection still works
  if (tag !== 'HTML' && tag !== 'BODY') {
    const directLang = normalizePageLanguageTag(el.getAttribute('lang'));
    if (directLang) return directLang;
  }
  return inheritedLang;
}

function collectVisibleTextFromElement(el: DomElementLike): string {
  const parts: string[] = [];

  const walk = (node: DomNodeLike) => {
    if (node.nodeType === TEXT_NODE) {
      const val = cleanText(node.nodeValue ?? '');
      if (val) parts.push(val);
      return;
    }
    if (node.nodeType !== ELEMENT_NODE) return;
    const childEl = node as DomElementLike;
    const tag = childEl.tagName?.toUpperCase();
    if (!tag || SKIP_TAGS.has(tag) || isElementHidden(childEl)) return;

    const children = childEl.childNodes;
    if (children && children.length > 0) {
      for (let i = 0; i < children.length; i += 1) {
        walk(children[i]);
      }
    } else if (childEl.textContent) {
      const val = cleanText(childEl.textContent);
      if (val) parts.push(val);
    }
  };

  walk(el);
  return cleanText(parts.join(' '));
}

function findLabelForControl(
  el: DomElementLike,
  rootDoc: DomDocumentLike | null
): { text: string; labelElement: DomElementLike | null } {
  const ariaLabel = cleanText(el.getAttribute('aria-label') ?? '');
  if (ariaLabel) return { text: ariaLabel, labelElement: null };

  const labelledBy = cleanText(el.getAttribute('aria-labelledby') ?? '');
  if (labelledBy && rootDoc?.getElementById) {
    const labelTexts = labelledBy
      .split(/\s+/)
      .map((id) => {
        const target = rootDoc.getElementById?.(id);
        return target ? collectVisibleTextFromElement(target) : '';
      })
      .filter(Boolean);
    if (labelTexts.length > 0) {
      return { text: cleanText(labelTexts.join(' ')), labelElement: null };
    }
  }

  const id = el.id || el.getAttribute('id');
  if (id && rootDoc?.querySelector) {
    try {
      const escapedId = id.replace(/"/g, '\\"');
      const labelEl = rootDoc.querySelector(`label[for="${escapedId}"]`);
      if (labelEl && !isElementHidden(labelEl)) {
        const text = collectVisibleTextFromElement(labelEl);
        if (text) return { text, labelElement: labelEl };
      }
    } catch {
      // Ignore invalid CSS selector characters in dynamic ids
    }
  }

  // Check ancestor <label>
  let parent = el.parentElement ?? null;
  while (parent) {
    if (parent.tagName?.toUpperCase() === 'LABEL') {
      const text = collectVisibleTextFromElement(parent);
      if (text) return { text, labelElement: parent };
      break;
    }
    parent = parent.parentElement ?? null;
  }

  const placeholder = cleanText(el.placeholder ?? el.getAttribute('placeholder') ?? '');
  if (placeholder) return { text: placeholder, labelElement: null };

  return { text: '', labelElement: null };
}

function describeFormControl(
  el: DomElementLike,
  rootDoc: DomDocumentLike | null
): { text: string; consumedLabel: DomElementLike | null } | null {
  const tag = el.tagName?.toUpperCase();
  const inputType = (el.type ?? el.getAttribute('type') ?? 'text').toLowerCase();
  if (inputType === 'hidden') return null;

  const { text: labelText, labelElement } = findLabelForControl(el, rootDoc);
  const parts: string[] = [];
  if (labelText) parts.push(labelText);

  if (tag === 'SELECT') {
    const idx = typeof el.selectedIndex === 'number' ? el.selectedIndex : -1;
    const selectedOpt = idx >= 0 && el.options ? el.options[idx] : undefined;
    const selectedLabel = cleanText(selectedOpt?.text ?? el.value ?? '');
    if (selectedLabel) {
      parts.push(`selected: ${selectedLabel}`);
    }
  } else if (inputType === 'checkbox' || inputType === 'radio') {
    const isChecked =
      typeof el.checked === 'boolean'
        ? el.checked
        : el.getAttribute('aria-checked') === 'true' || el.getAttribute('checked') !== null;
    parts.push(isChecked ? 'checked' : 'unchecked');
  } else if (inputType === 'range') {
    const val = cleanText(el.value ?? el.getAttribute('aria-valuetext') ?? el.getAttribute('value') ?? '');
    if (val) parts.push(`value ${val}`);
  } else {
    const val = cleanText(el.value ?? '');
    if (val && inputType !== 'password') {
      parts.push(`current value: ${val}`);
    } else {
      const placeholder = cleanText(el.placeholder ?? el.getAttribute('placeholder') ?? '');
      if (placeholder && placeholder.toLowerCase() !== labelText.toLowerCase()) {
        parts.push(placeholder);
      }
    }
  }

  const combined = cleanText(parts.join(', '));
  if (!isMeaningfulText(combined)) return null;
  return { text: combined, consumedLabel: labelElement };
}

function describeInteractiveControl(el: DomElementLike): string | null {
  const ariaLabel = cleanText(el.getAttribute('aria-label') ?? '');
  const visibleText = collectVisibleTextFromElement(el);
  const baseLabel = ariaLabel || visibleText;
  if (!isMeaningfulText(baseLabel)) return null;

  const states: string[] = [];
  const role = el.getAttribute('role');
  if (role === 'tab' && el.getAttribute('aria-selected') === 'true') {
    states.push('selected');
  }
  if (role === 'switch') {
    states.push(el.getAttribute('aria-checked') === 'true' ? 'on' : 'off');
  } else if (el.getAttribute('aria-pressed') === 'true') {
    states.push('active');
  }
  if (el.disabled || el.getAttribute('aria-disabled') === 'true') {
    states.push('disabled');
  }

  const suffix = states.length > 0 ? ` (${states.join(', ')})` : '';
  return `${baseLabel}${suffix}`;
}

function hasSemanticChildren(el: DomElementLike): boolean {
  const children = el.childNodes;
  if (!children) return false;
  for (let i = 0; i < children.length; i += 1) {
    const child = children[i];
    if (child.nodeType === ELEMENT_NODE) {
      const childEl = child as DomElementLike;
      const tag = childEl.tagName?.toUpperCase();
      if (
        tag &&
        !SKIP_TAGS.has(tag) &&
        !isElementHidden(childEl) &&
        (HEADING_TAGS.has(tag) ||
          FORM_CONTROL_TAGS.has(tag) ||
          INTERACTIVE_TAGS.has(tag) ||
          tag === 'P' ||
          tag === 'LI' ||
          tag === 'SECTION' ||
          tag === 'ARTICLE' ||
          tag === 'DIV' ||
          tag === 'HEADER' ||
          tag === 'FOOTER' ||
          tag === 'UL' ||
          tag === 'OL' ||
          tag === 'TABLE' ||
          tag === 'FORM' ||
          tag === 'LABEL')
      ) {
        return true;
      }
    }
  }
  return false;
}

function findActiveModalDialog(doc: DomDocumentLike): DomElementLike | null {
  if (!doc.querySelectorAll) return null;
  const dialogs = doc.querySelectorAll('[role="dialog"][aria-modal="true"]');
  for (let i = dialogs.length - 1; i >= 0; i -= 1) {
    const dialog = dialogs[i];
    if (!dialog || isElementHidden(dialog)) continue;
    // Ensure no ancestor marks it ignored
    if (dialog.closest?.('[data-page-reader-ignore="true"]')) continue;
    return dialog;
  }
  return null;
}

function findExternalNotifications(
  doc: DomDocumentLike,
  mainRoot: DomElementLike | null
): DomElementLike[] {
  if (!doc.querySelectorAll) return [];
  const results: DomElementLike[] = [];
  const nodes = doc.querySelectorAll('[role="alert"], [role="status"]');
  for (let i = 0; i < nodes.length; i += 1) {
    const el = nodes[i];
    if (!el || isElementHidden(el)) continue;
    if (el.closest?.('[data-page-reader-ignore="true"]')) continue;
    // Skip if already inside mainRoot so we never read it twice
    if (mainRoot && isDescendantOf(el, mainRoot)) continue;
    results.push(el);
  }
  return results;
}

function isDescendantOf(node: DomElementLike, ancestor: DomElementLike): boolean {
  let cursor: DomElementLike | null | undefined = node;
  let guard = 0;
  while (cursor && guard < 60) {
    if (cursor === ancestor) return true;
    cursor = cursor.parentElement;
    guard += 1;
  }
  return false;
}

/**
 * Extracts all meaningful visible content from the active page (or currently open modal dialog)
 * in logical DOM reading order, preserving per-section language metadata and skipping hidden,
 * decorative, technical, or duplicated content.
 */
export function extractPageReadingSegments(
  docOrRoot: DomDocumentLike | DomElementLike | null | undefined,
  options: ExtractPageOptions = {}
): PageReadingResult {
  const fallbackLanguage = normalizePageLanguageTag(options.fallbackLanguage) ?? 'en-US';
  const maxSegments = options.maxSegments ?? 180;

  if (!docOrRoot) {
    return {
      segments: [],
      fullText: '',
      languagesDetected: [],
      scope: 'document',
      isEmpty: true,
    };
  }

  const isElement = 'tagName' in docOrRoot && typeof docOrRoot.tagName === 'string';
  const doc: DomDocumentLike | null = isElement ? null : (docOrRoot as DomDocumentLike);

  let scope: 'dialog' | 'main' | 'document' = 'document';
  let rootElement: DomElementLike | null = null;
  let extraNotifications: DomElementLike[] = [];

  if (isElement) {
    rootElement = docOrRoot as DomElementLike;
    scope = rootElement.getAttribute('role') === 'dialog' ? 'dialog' : 'main';
  } else if (doc) {
    const activeDialog = findActiveModalDialog(doc);
    if (activeDialog) {
      rootElement = activeDialog;
      scope = 'dialog';
    } else {
      const mainEl =
        doc.getElementById?.('main-content') ??
        doc.querySelector?.('main') ??
        doc.body ??
        doc.documentElement ??
        null;
      rootElement = mainEl;
      scope = mainEl && (mainEl.id === 'main-content' || mainEl.tagName?.toUpperCase() === 'MAIN')
        ? 'main'
        : 'document';
      extraNotifications = findExternalNotifications(doc, rootElement);
    }
  }

  if (!rootElement) {
    return {
      segments: [],
      fullText: '',
      languagesDetected: [],
      scope,
      isEmpty: true,
    };
  }

  const segments: PageSpeechSegment[] = [];
  const seenNormalized = new Set<string>();
  const consumedLabels = new Set<DomElementLike>();
  let lastNormalized = '';

  const pushText = (rawText: string, kind: PageSegmentKind, sectionLang: string | null) => {
    if (segments.length >= maxSegments) return;
    const parts = splitMultilingualBlock(rawText, kind, sectionLang, fallbackLanguage);
    for (const seg of parts) {
      if (segments.length >= maxSegments) break;
      const normKey = seg.text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
      if (!normKey) continue;

      // Always skip consecutive duplicates
      if (normKey === lastNormalized) continue;

      // Deduplicate repeated identical labels/buttons/chrome (e.g., repeated "Listen" or "Quiz" on 12 cards)
      const isShortRepeatedControl =
        (kind === 'button' || normKey.length <= 42) && seenNormalized.has(normKey);
      if (isShortRepeatedControl) continue;

      // Deduplicate exact identical paragraphs/cards appearing multiple times
      if (seenNormalized.has(normKey)) continue;

      seenNormalized.add(normKey);
      lastNormalized = normKey;
      segments.push(seg);
    }
  };

  // Pre-scan labels bound to form controls so labels aren't read twice (once as <label>, once with <input>)
  if (rootElement.querySelectorAll) {
    const controls = rootElement.querySelectorAll('input, select, textarea');
    for (let i = 0; i < controls.length; i += 1) {
      const ctrl = controls[i];
      if (!ctrl || isElementHidden(ctrl)) continue;
      const { labelElement } = findLabelForControl(ctrl, doc);
      if (labelElement) consumedLabels.add(labelElement);
    }
  }

  const walkElement = (el: DomElementLike, inheritedLang: string | null) => {
    if (segments.length >= maxSegments) return;
    const tag = el.tagName?.toUpperCase();
    if (!tag || SKIP_TAGS.has(tag) || isElementHidden(el)) return;

    // Skip repeated global sidebar/header nav chrome when reading document body unless explicitly included
    if (
      !options.includeGlobalNav &&
      scope === 'document' &&
      (tag === 'ASIDE' || tag === 'NAV') &&
      el.getAttribute('role') !== 'tablist'
    ) {
      return;
    }

    const sectionLang = getEffectiveSectionLang(el, inheritedLang);
    const role = el.getAttribute('role');

    // 1. Headings
    if (HEADING_TAGS.has(tag)) {
      const headingText = cleanText(el.getAttribute('aria-label') ?? '') || collectVisibleTextFromElement(el);
      if (headingText) {
        pushText(headingText, 'heading', sectionLang);
      }
      return;
    }

    // 2. Form controls (input, select, textarea)
    if (FORM_CONTROL_TAGS.has(tag)) {
      const described = describeFormControl(el, doc);
      if (described) {
        if (described.consumedLabel) consumedLabels.add(described.consumedLabel);
        pushText(described.text, 'form', sectionLang);
      }
      return;
    }

    // 3. Labels already associated with a form control
    if (tag === 'LABEL' && consumedLabels.has(el)) {
      // Still traverse any nested form control inside wrapping <label>
      const children = el.childNodes;
      if (children) {
        for (let i = 0; i < children.length; i += 1) {
          const child = children[i];
          if (child.nodeType === ELEMENT_NODE) {
            const childEl = child as DomElementLike;
            if (FORM_CONTROL_TAGS.has(childEl.tagName?.toUpperCase())) {
              walkElement(childEl, sectionLang);
            }
          }
        }
      }
      return;
    }

    // 4. Interactive buttons, links, switches, tabs
    if (INTERACTIVE_TAGS.has(tag) || role === 'button' || role === 'tab' || role === 'switch') {
      const controlText = describeInteractiveControl(el);
      if (controlText) {
        pushText(controlText, 'button', sectionLang);
      }
      return;
    }

    // 5. Alerts, status banners, progress bars
    if (role === 'alert' || role === 'status') {
      const bannerText = collectVisibleTextFromElement(el);
      if (bannerText) {
        pushText(bannerText, 'status', sectionLang);
      }
      return;
    }

    if (role === 'progressbar') {
      const label = cleanText(el.getAttribute('aria-label') ?? '');
      const valNow = cleanText(el.getAttribute('aria-valuenow') ?? '');
      const valText = cleanText(el.getAttribute('aria-valuetext') ?? '');
      const summary = cleanText([label, valText || (valNow ? `${valNow}%` : '')].filter(Boolean).join(': '));
      if (summary) {
        pushText(summary, 'status', sectionLang);
      }
      return;
    }

    // 6. Leaf paragraphs, list items, table cells, descriptions
    if (
      (tag === 'P' || tag === 'BLOCKQUOTE' || tag === 'FIGCAPTION' || tag === 'DT' || tag === 'DD' || tag === 'TD' || tag === 'TH') &&
      !hasSemanticChildren(el)
    ) {
      const text = collectVisibleTextFromElement(el);
      if (text) {
        pushText(text, 'paragraph', sectionLang);
      }
      return;
    }

    if (tag === 'LI' && !hasSemanticChildren(el)) {
      const text = collectVisibleTextFromElement(el);
      if (text) {
        pushText(text, 'list', sectionLang);
      }
      return;
    }

    // 7. Generic containers: walk childNodes in exact DOM order, collecting direct text nodes cleanly
    const children = el.childNodes;
    if (!children || children.length === 0) {
      const leafText = cleanText(el.textContent ?? '');
      if (leafText) {
        pushText(leafText, 'text', sectionLang);
      }
      return;
    }

    let inlineBuffer: string[] = [];
    const flushInline = () => {
      if (inlineBuffer.length === 0) return;
      const joined = cleanText(inlineBuffer.join(' '));
      inlineBuffer = [];
      if (joined) {
        pushText(joined, tag === 'ARTICLE' ? 'card' : 'text', sectionLang);
      }
    };

    for (let i = 0; i < children.length; i += 1) {
      const child = children[i];
      if (child.nodeType === TEXT_NODE) {
        const val = cleanText(child.nodeValue ?? '');
        if (val) inlineBuffer.push(val);
      } else if (child.nodeType === ELEMENT_NODE) {
        const childEl = child as DomElementLike;
        const childTag = childEl.tagName?.toUpperCase();
        if (!childTag || SKIP_TAGS.has(childTag) || isElementHidden(childEl)) continue;

        // Keep inline phrasing tags (strong, em, span, code, mark, small, b, i) merged with sibling text
        // unless they explicitly switch language or carry interactive roles.
        const isInlinePhrasing =
          (childTag === 'SPAN' ||
            childTag === 'STRONG' ||
            childTag === 'B' ||
            childTag === 'EM' ||
            childTag === 'I' ||
            childTag === 'CODE' ||
            childTag === 'MARK' ||
            childTag === 'SMALL' ||
            childTag === 'TIME' ||
            childTag === 'ABBR') &&
          !childEl.getAttribute('lang') &&
          !childEl.getAttribute('role') &&
          !hasSemanticChildren(childEl);

        if (isInlinePhrasing) {
          const text = collectVisibleTextFromElement(childEl);
          if (text) inlineBuffer.push(text);
        } else {
          flushInline();
          walkElement(childEl, sectionLang);
        }
      }
    }

    flushInline();
  };

  // Walk main scope first in logical order
  walkElement(rootElement, null);

  // Append active external notifications/toasts (e.g. status alerts outside #main-content)
  for (const notice of extraNotifications) {
    walkElement(notice, null);
  }

  // Fallback to document title if main content yielded nothing at all
  if (segments.length === 0 && doc?.title && isMeaningfulText(doc.title)) {
    pushText(doc.title, 'heading', null);
  }

  const languagesDetected = Array.from(new Set(segments.map((s) => s.languageCode)));
  const fullText = segments.map((s) => s.text).join('. ');

  return {
    segments,
    fullText,
    languagesDetected,
    scope,
    isEmpty: segments.length === 0,
  };
}

export function getPageLanguageSummary(languagesDetected: string[]): string {
  if (languagesDetected.length === 0) return '';
  return languagesDetected.map((code) => getLanguageOption(code).name).join(', ');
}

/**
 * Coalesces consecutive segments sharing the same language into natural spoken batches
 * (up to maxChars) so server TTS synthesizes an entire Tamil page in 2-3 requests
 * instead of dozens of tiny per-element calls that trigger rate limits.
 */
export function coalesceSegmentsForServerTts<T extends { text: string; languageCode: string }>(
  segments: T[],
  maxChars = 850
): Array<{ text: string; languageCode: string; sourceCount: number }> {
  const safeMax = Math.max(120, Math.min(1050, Math.floor(maxChars)));
  const batched: Array<{ text: string; languageCode: string; sourceCount: number }> = [];

  for (const seg of segments) {
    const cleaned = cleanText(seg.text);
    if (!isMeaningfulText(cleaned)) continue;
    const lang = normalizePageLanguageTag(seg.languageCode) ?? seg.languageCode ?? 'en-US';
    const prev = batched[batched.length - 1];

    if (prev && prev.languageCode === lang) {
      const separator = /[.!?।。؟:]$/.test(prev.text) ? ' ' : '. ';
      if (prev.text.length + separator.length + cleaned.length <= safeMax) {
        prev.text = `${prev.text}${separator}${cleaned}`;
        prev.sourceCount += 1;
        continue;
      }
    }

    batched.push({
      text: cleaned,
      languageCode: lang,
      sourceCount: 1,
    });
  }

  return batched;
}
