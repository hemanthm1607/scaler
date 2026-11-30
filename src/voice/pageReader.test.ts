import test from 'node:test';
import assert from 'node:assert/strict';
import {
  detectTextLanguage,
  extractPageReadingSegments,
  getPageLanguageSummary,
  normalizePageLanguageTag,
  splitMultilingualBlock,
  type DomDocumentLike,
  type DomElementLike,
  type DomNodeLike,
} from './pageReader.ts';

interface MockElOptions {
  id?: string;
  className?: string;
  attrs?: Record<string, string>;
  hidden?: boolean;
  disabled?: boolean;
  checked?: boolean;
  value?: string;
  placeholder?: string;
  type?: string;
  selectedIndex?: number;
  options?: Array<{ text?: string; value?: string }>;
}

function textNode(value: string): DomNodeLike {
  return {
    nodeType: 3,
    nodeValue: value,
    textContent: value,
    childNodes: [],
    parentElement: null,
  };
}

function matchesSimpleSelector(el: DomElementLike, selector: string): boolean {
  const s = selector.trim();
  if (!s) return false;
  if (s.includes(',')) {
    return s.split(',').some((part) => matchesSimpleSelector(el, part));
  }
  const tagMatch = s.match(/^([a-zA-Z0-9_-]+)/);
  if (tagMatch && el.tagName.toUpperCase() !== tagMatch[1].toUpperCase()) {
    return false;
  }
  const attrRegex = /\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]/g;
  let m: RegExpExecArray | null;
  while ((m = attrRegex.exec(s)) !== null) {
    const attrName = m[1];
    const expected = m[2];
    const actual = el.getAttribute(attrName);
    if (actual === null) return false;
    if (expected !== undefined && actual !== expected) return false;
  }
  return true;
}

function collectMatchingDescendants(root: DomElementLike, selector: string): DomElementLike[] {
  const results: DomElementLike[] = [];
  const visit = (node: DomNodeLike) => {
    if (node.nodeType !== 1) return;
    const el = node as DomElementLike;
    if (el !== root && matchesSimpleSelector(el, selector)) {
      results.push(el);
    }
    const kids = el.childNodes ?? [];
    for (let i = 0; i < kids.length; i += 1) {
      visit(kids[i]);
    }
  };
  visit(root);
  return results;
}

function el(
  tagName: string,
  opts: MockElOptions = {},
  children: Array<DomNodeLike | string> = []
): DomElementLike {
  const attrs: Record<string, string> = { ...(opts.attrs ?? {}) };
  if (opts.id) attrs.id = opts.id;
  if (opts.className) attrs.class = opts.className;
  if (opts.placeholder) attrs.placeholder = opts.placeholder;
  if (opts.type) attrs.type = opts.type;

  const childNodes: DomNodeLike[] = children.map((c) =>
    typeof c === 'string' ? textNode(c) : c
  );

  const node: DomElementLike = {
    nodeType: 1,
    tagName: tagName.toUpperCase(),
    id: opts.id,
    className: opts.className,
    hidden: opts.hidden,
    disabled: opts.disabled,
    checked: opts.checked,
    value: opts.value,
    placeholder: opts.placeholder,
    type: opts.type,
    selectedIndex: opts.selectedIndex,
    options: opts.options,
    childNodes,
    parentElement: null,
    get textContent(): string {
      return childNodes.map((c) => c.textContent ?? c.nodeValue ?? '').join('');
    },
    getAttribute(name: string): string | null {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    querySelector(selector: string): DomElementLike | null {
      return collectMatchingDescendants(node, selector)[0] ?? null;
    },
    querySelectorAll(selector: string): DomElementLike[] {
      return collectMatchingDescendants(node, selector);
    },
    closest(selector: string): DomElementLike | null {
      let cur: DomElementLike | null | undefined = node;
      while (cur) {
        if (matchesSimpleSelector(cur, selector)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
  };

  for (const child of childNodes) {
    child.parentElement = node;
  }

  return node;
}

function createMockDoc(bodyChildren: DomElementLike[], title = 'Speak2Learn'): DomDocumentLike {
  const body = el('body', {}, bodyChildren);
  const html = el('html', { attrs: { lang: 'en' } }, [body]);

  const findById = (root: DomElementLike, id: string): DomElementLike | null => {
    if (root.id === id || root.getAttribute('id') === id) return root;
    const kids = root.childNodes ?? [];
    for (let i = 0; i < kids.length; i += 1) {
      if (kids[i].nodeType === 1) {
        const found = findById(kids[i] as DomElementLike, id);
        if (found) return found;
      }
    }
    return null;
  };

  return {
    title,
    documentElement: html,
    body,
    getElementById(id: string) {
      return findById(html, id);
    },
    querySelector(selector: string) {
      return collectMatchingDescendants(html, selector)[0] ?? null;
    },
    querySelectorAll(selector: string) {
      return collectMatchingDescendants(html, selector);
    },
  };
}

test('extracts complete meaningful page content in logical DOM order including cards, forms, progress, buttons, and external alerts', () => {
  const main = el('main', { id: 'main-content' }, [
    el('h1', {}, ['Explore Guided Learning']),
    el('p', {}, ['Choose a topic to practice with your voice tutor.']),
    el('article', {}, [
      el('h2', {}, ['Photosynthesis Basics']),
      el('p', {}, ['Learn how plants convert sunlight into chemical energy.']),
      el('div', {
        attrs: {
          role: 'progressbar',
          'aria-label': 'Lesson mastery',
          'aria-valuenow': '75',
        },
      }),
      el('button', { attrs: { 'aria-label': 'Start Photosynthesis lesson' } }, ['Start']),
    ]),
    el('form', {}, [
      el('label', { attrs: { for: 'goal-input' } }, ['Daily study goal']),
      el('input', { id: 'goal-input', type: 'text', value: '20 minutes' }),
      el('label', { attrs: { for: 'lang-select' } }, ['Tutor language']),
      el('select', {
        id: 'lang-select',
        selectedIndex: 1,
        options: [
          { text: 'English', value: 'en-US' },
          { text: 'Tamil', value: 'ta-IN' },
        ],
      }),
      el('label', {}, [
        el('input', { type: 'checkbox', checked: true }),
        'Auto-play replies',
      ]),
    ]),
  ]);

  const toast = el('div', { attrs: { role: 'status' } }, [
    'Settings saved successfully.',
  ]);

  const doc = createMockDoc([
    el('aside', {}, [el('nav', {}, [el('button', {}, ['Repeated Sidebar Link'])])]),
    main,
    toast,
  ]);

  const result = extractPageReadingSegments(doc, { fallbackLanguage: 'en-US' });

  assert.equal(result.scope, 'main');
  assert.equal(result.isEmpty, false);

  const texts = result.segments.map((s) => s.text);
  assert.equal(texts[0], 'Explore Guided Learning');
  assert.equal(texts[1], 'Choose a topic to practice with your voice tutor.');
  assert.equal(texts[2], 'Photosynthesis Basics');
  assert.equal(texts[3], 'Learn how plants convert sunlight into chemical energy.');
  assert.ok(texts.includes('Lesson mastery: 75%'));
  assert.ok(texts.includes('Start Photosynthesis lesson'));
  assert.ok(texts.includes('Daily study goal, current value: 20 minutes'));
  assert.ok(texts.includes('Tutor language, selected: Tamil'));
  assert.ok(texts.includes('Auto-play replies, checked'));
  assert.ok(texts.includes('Settings saved successfully.'));

  // Form labels bound to inputs must NOT be read separately a second time
  assert.equal(texts.filter((t) => t === 'Daily study goal').length, 0);
  // Global sidebar chrome outside #main-content must be skipped
  assert.equal(texts.some((t) => t.includes('Repeated Sidebar Link')), false);
});

test('skips CSS, JS, hidden elements, decorative icons, ignored assistant chrome, and deduplicates repeated labels', () => {
  const main = el('main', { id: 'main-content' }, [
    el('style', {}, ['.secret-css { color: red; }']),
    el('script', {}, ['console.log("do not read javascript");']),
    el('noscript', {}, ['Enable JS']),
    el('svg', {}, [el('text', {}, ['IconGlyph'])]),
    el('div', { hidden: true }, ['Hidden attribute text']),
    el('div', { attrs: { 'aria-hidden': 'true' } }, ['Decorative aria-hidden text']),
    el('div', { attrs: { style: 'display: none;' } }, ['Display none text']),
    el('div', { className: 'hidden md:block' }, ['Tailwind hidden text']),
    el('div', { attrs: { 'data-page-reader-ignore': 'true' } }, ['Voice assistant internal chrome']),
    el('h1', {}, ['My Learning']),
    el('p', {}, ['Track your real progress across lessons.']),
    el('p', {}, ['Track your real progress across lessons.']),
    el('button', {}, ['Listen']),
    el('button', {}, ['Listen']),
    el('button', {}, ['Listen']),
    el('span', {}, ['••• —']),
  ]);

  const doc = createMockDoc([main]);
  const result = extractPageReadingSegments(doc);
  const joined = result.fullText;

  assert.ok(joined.includes('My Learning'));
  assert.ok(joined.includes('Track your real progress across lessons.'));
  assert.equal(joined.includes('secret-css'), false);
  assert.equal(joined.includes('console.log'), false);
  assert.equal(joined.includes('Enable JS'), false);
  assert.equal(joined.includes('IconGlyph'), false);
  assert.equal(joined.includes('Hidden attribute text'), false);
  assert.equal(joined.includes('Decorative aria-hidden text'), false);
  assert.equal(joined.includes('Display none text'), false);
  assert.equal(joined.includes('Tailwind hidden text'), false);
  assert.equal(joined.includes('Voice assistant internal chrome'), false);

  // Deduplication: repeated paragraph and repeated "Listen" buttons appear only once
  assert.equal(result.segments.filter((s) => s.text === 'Listen').length, 1);
  assert.equal(
    result.segments.filter((s) => s.text === 'Track your real progress across lessons.').length,
    1
  );
});

test('detects per-section languages on multilingual pages without forcing the entire page into one language', () => {
  const main = el('main', { id: 'main-content' }, [
    el('h1', {}, ['Multilingual Practice']),
    el('p', {}, ['Practice speaking in multiple languages naturally.']),
    el('section', { attrs: { lang: 'ta-IN' } }, [
      el('h2', {}, ['தமிழ் பயிற்சி']),
      el('p', {}, ['வணக்கம்! இன்று நாம் ஒளிச்சேர்க்கை பற்றி கற்போம்.']),
    ]),
    el('section', {}, [
      el('p', {}, ['नमस्ते! आज हम विज्ञान का नया पाठ सीखेंगे।']),
    ]),
    el('section', { attrs: { lang: 'es-ES' } }, [
      el('p', {}, ['Hola, practica tus frases diarias en español.']),
    ]),
  ]);

  const doc = createMockDoc([main]);
  const result = extractPageReadingSegments(doc, { fallbackLanguage: 'en-US' });

  assert.equal(result.segments[0]?.languageCode, 'en-US');
  assert.equal(result.segments[1]?.languageCode, 'en-US');

  const tamilSeg = result.segments.find((s) => s.text.includes('வணக்கம்'));
  const hindiSeg = result.segments.find((s) => s.text.includes('नमस्ते'));
  const spanishSeg = result.segments.find((s) => s.text.includes('Hola'));

  assert.equal(tamilSeg?.languageCode, 'ta-IN');
  assert.equal(hindiSeg?.languageCode, 'hi-IN');
  assert.equal(spanishSeg?.languageCode, 'es-ES');

  assert.ok(result.languagesDetected.includes('en-US'));
  assert.ok(result.languagesDetected.includes('ta-IN'));
  assert.ok(result.languagesDetected.includes('hi-IN'));
  assert.ok(result.languagesDetected.includes('es-ES'));
  assert.ok(getPageLanguageSummary(result.languagesDetected).includes('Tamil'));
});

test('prioritizes an open accessible modal dialog over background page content', () => {
  const main = el('main', { id: 'main-content' }, [
    el('h1', {}, ['Background Page Heading']),
    el('p', {}, ['Background description that should not distract while dialog is open.']),
  ]);
  const modal = el('div', { attrs: { role: 'dialog', 'aria-modal': 'true' } }, [
    el('h2', {}, ['Quiz Summary']),
    el('p', {}, ['You answered 3 out of 4 questions correctly.']),
    el('button', {}, ['Close Summary']),
  ]);

  const doc = createMockDoc([main, modal]);
  const result = extractPageReadingSegments(doc);

  assert.equal(result.scope, 'dialog');
  assert.equal(result.segments[0]?.text, 'Quiz Summary');
  assert.ok(result.fullText.includes('You answered 3 out of 4 questions correctly.'));
  assert.equal(result.fullText.includes('Background Page Heading'), false);
});

test('handles empty pages gracefully and reflects dynamic content updates on re-read', () => {
  const emptyMain = el('main', { id: 'main-content' }, [
    el('div', { attrs: { 'aria-hidden': 'true' } }, ['Only decorative icon']),
  ]);
  const emptyDoc = createMockDoc([emptyMain], '');
  const emptyResult = extractPageReadingSegments(emptyDoc);
  assert.equal(emptyResult.isEmpty, true);
  assert.equal(emptyResult.segments.length, 0);

  // Dynamically add new content into main
  const dynamicParagraph = el('p', {}, ['New tutor explanation: Gravity pulls objects toward mass.']);
  (emptyMain.childNodes as DomNodeLike[]).push(dynamicParagraph);

  const updatedResult = extractPageReadingSegments(emptyDoc);
  assert.equal(updatedResult.isEmpty, false);
  assert.ok(updatedResult.fullText.includes('Gravity pulls objects toward mass.'));
});

test('splitMultilingualBlock and detectTextLanguage handle mixed-script blocks accurately', () => {
  assert.equal(normalizePageLanguageTag('ta_IN'), 'ta-IN');
  assert.equal(normalizePageLanguageTag('hi'), 'hi-IN');
  assert.equal(detectTextLanguage('தமிழ் மொழி மிகவும் அழகானது.', null, 'en-US'), 'ta-IN');
  assert.equal(detectTextLanguage('Привет', null, 'en-US'), 'en-US');

  const mixed = splitMultilingualBlock(
    'Welcome to Speak2Learn. வணக்கம், இன்று அறிவியல் கற்போம்!',
    'paragraph',
    null,
    'en-US'
  );
  assert.equal(mixed.length, 2);
  assert.equal(mixed[0].languageCode, 'en-US');
  assert.equal(mixed[1].languageCode, 'ta-IN');
});
