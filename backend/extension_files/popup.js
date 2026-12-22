const API_DEFAULT = 'https://career-mentor-api-jatin.azurewebsites.net';
const API_LOCAL = 'http://localhost:8001';
const WEB_DEFAULT = 'https://career-mentor-ai.vercel.app';
const WEB_LOCAL = 'http://localhost:3000';
const MAX_PDF_BYTES = 10 * 1024 * 1024;
const MAX_DESC_LEN = 15000;

// Locked engine — matches backend and web application
const LOCKED_MODEL = 'openai/gpt-oss-120b';
const LOCKED_DEPTH = 'Comprehensive';

const $ = (id) => document.getElementById(id);

const parseList = (v) => {
  if (!v) return [];
  if (Array.isArray(v)) return v.map(String).map((s) => s.trim()).filter(Boolean);
  if (typeof v === 'string') {
    const trimmed = v.trim();
    if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
      try {
        const parsed = JSON.parse(trimmed);
        if (Array.isArray(parsed)) return parsed.map(String).map((s) => s.trim()).filter(Boolean);
      } catch {}
    }
    return trimmed.split(',').map((s) => s.trim()).filter((s) => s.length > 1);
  }
  return [];
};

const normalizeUrl = (raw, fallback) => {
  const cleaned = String(raw || '').trim().replace(/\/+$/, '');
  return cleaned || fallback;
};

const countWords = (text) => {
  const t = String(text || '').trim();
  return t ? t.split(/\s+/).length : 0;
};

const fetchWithTimeout = async (url, options = {}, timeoutMs = 15000) => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
};

let lastResult = null;
let lastAnalyzedJobTitle = '';
let detectedJobData = null;
let manualMode = false;
let resumeMode = 'pdf';
let loaderTimer = null;
let loaderStepTimers = [];
let toastTimer = null;

// ══════════════════════════════════════════════════════════════
// TAB SWITCHING (sliding blue underline matching website)
// ══════════════════════════════════════════════════════════════
const tabBar = $('tabBar');
const tabIndicator = $('tabIndicator');
const allTabs = document.querySelectorAll('.tab');

function positionIndicator(tab) {
  if (!tab || !tabBar || !tabIndicator) return;
  const barRect = tabBar.getBoundingClientRect();
  const tabRect = tab.getBoundingClientRect();
  if (!tabRect.width) return;
  tabIndicator.style.left = (tabRect.left - barRect.left) + 'px';
  tabIndicator.style.width = tabRect.width + 'px';
}

function switchTab(tabKey) {
  allTabs.forEach((t) => {
    const active = t.dataset.tab === tabKey;
    t.classList.toggle('active', active);
    t.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-content').forEach((p) => p.classList.remove('active'));

  const targetTab = document.querySelector(`[data-tab="${tabKey}"]`);
  const targetPanel = $('panel' + tabKey.charAt(0).toUpperCase() + tabKey.slice(1));
  if (targetTab && targetPanel) {
    targetPanel.classList.add('active');
    requestAnimationFrame(() => positionIndicator(targetTab));
  }
  if (tabKey === 'settings') {
    checkBackendSilent();
  }
}

allTabs.forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
$('resumeQuickPill').addEventListener('click', () => switchTab('resume'));

window.addEventListener('load', () => positionIndicator(document.querySelector('.tab.active')));
window.addEventListener('resize', () => positionIndicator(document.querySelector('.tab.active')));
if (document.fonts?.ready) {
  document.fonts.ready.then(() => positionIndicator(document.querySelector('.tab.active')));
}

// ══════════════════════════════════════════════════════════════
// MANUAL JD DRAWER (makes extension work on ANY job site)
// ══════════════════════════════════════════════════════════════
function getActiveJobPayload() {
  if (manualMode) {
    const desc = $('inputManualJd').value.trim().slice(0, MAX_DESC_LEN);
    const title = $('inputManualTitle').value.trim() || 'Custom Job Description';
    if (!desc) return null;
    return { title, company: 'Pasted manually', description: desc, source: 'manual' };
  }
  return detectedJobData;
}

function syncAnalyzeButton() {
  const activeJob = getActiveJobPayload();
  const hasResults = !$('results').hidden;
  $('btnAnalyze').disabled = !activeJob;
  $('analyzeActionBlock').hidden = hasResults;
}

function setManualMode(open) {
  manualMode = open;
  $('manualJdBox').hidden = !open;
  $('btnToggleManualJd').setAttribute('aria-expanded', String(open));
  $('manualJdToggleText').textContent = open ? 'Hide manual job input' : 'Paste job description manually';
  if (open) {
    $('inputManualJd').focus();
    $('analyzeActionBlock').hidden = false;
  }
  syncAnalyzeButton();
}

$('btnToggleManualJd').addEventListener('click', () => setManualMode(!manualMode));

$('inputManualJd').addEventListener('input', () => {
  const words = countWords($('inputManualJd').value);
  $('manualJdCount').textContent = `${words} word${words === 1 ? '' : 's'}`;
  chrome.storage.local.set({ manualJd: $('inputManualJd').value }).catch(() => {});
  syncAnalyzeButton();
});

$('inputManualTitle').addEventListener('input', () => {
  chrome.storage.local.set({ manualTitle: $('inputManualTitle').value }).catch(() => {});
});

$('btnClearManualJd').addEventListener('click', () => {
  $('inputManualJd').value = '';
  $('inputManualTitle').value = '';
  $('manualJdCount').textContent = '0 words';
  chrome.storage.local.remove(['manualJd', 'manualTitle']).catch(() => {});
  syncAnalyzeButton();
});

// ══════════════════════════════════════════════════════════════
// ONBOARDING GUIDE
// ══════════════════════════════════════════════════════════════
const ONBOARDING_STEPS = [
  {
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>',
    title: 'Save your resume once',
    desc: 'Open the Resume tab to upload a PDF (up to 10 MB) or paste plain text. It stays saved locally in Chrome storage.',
  },
  {
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"/></svg>',
    title: 'Scan any job or paste a JD',
    desc: 'Auto-scans LinkedIn and JSON-LD job boards (Indeed, Greenhouse, Lever, etc.), or paste any JD manually right in the Analyze tab.',
  },
  {
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9 12l2 2 4-4"/></svg>',
    title: 'Run Full Audit',
    desc: 'Every scan uses GPT-OSS 120B in Full Audit mode. Results stay saved in the popup even if you click away or switch tabs.',
  },
  {
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/></svg>',
    title: 'Copy gaps or open Full App',
    desc: 'Click any skill pill to copy it, copy a Markdown summary, or jump to the full web app for curated playlists and PDF export.',
  },
];

let obStep = 0;

function renderOnboardingStep() {
  const step = ONBOARDING_STEPS[obStep];
  $('obStepLabel').textContent = `0${obStep + 1} / 0${ONBOARDING_STEPS.length}`;
  $('obIcon').innerHTML = step.icon;
  $('obTitle').textContent = step.title;
  $('obDesc').textContent = step.desc;

  const bars = $('obDots').children;
  for (let i = 0; i < bars.length; i++) {
    bars[i].classList.toggle('active', i <= obStep);
  }
  $('obNext').textContent = obStep === ONBOARDING_STEPS.length - 1 ? 'Done' : 'Next';
  $('obSkip').textContent = obStep === ONBOARDING_STEPS.length - 1 ? 'Close' : 'Skip';
}

function showOnboarding() {
  obStep = 0;
  renderOnboardingStep();
  $('onboardingOverlay').hidden = false;
}

function hideOnboarding() {
  $('onboardingOverlay').hidden = true;
  chrome.storage.local.set({ onboardingSeen: true }).catch(() => {});
}

$('btnHowTo').addEventListener('click', showOnboarding);
$('obClose').addEventListener('click', hideOnboarding);
$('obSkip').addEventListener('click', hideOnboarding);
$('obNext').addEventListener('click', () => {
  if (obStep < ONBOARDING_STEPS.length - 1) {
    obStep++;
    renderOnboardingStep();
  } else {
    hideOnboarding();
  }
});
$('onboardingOverlay').addEventListener('click', (e) => {
  if (e.target === $('onboardingOverlay')) hideOnboarding();
});

// ══════════════════════════════════════════════════════════════
// SETTINGS
// ══════════════════════════════════════════════════════════════
function updateApiModeBadge(url) {
  const isLocal = /localhost|127\.0\.0\.1/i.test(url || '');
  $('apiModeBadge').textContent = isLocal ? 'Local :8001' : 'Cloud';
  $('apiModeBadge').title = `API server: ${url}`;
}

async function loadSettings() {
  try {
    await chrome.storage.local.remove(['model', 'depth']);
    const s = await chrome.storage.local.get(['apiUrl', 'webUrl', 'manualJd', 'manualTitle']);
    const apiUrl = normalizeUrl(s.apiUrl, API_DEFAULT);
    const webUrl = normalizeUrl(s.webUrl, WEB_DEFAULT);
    $('inputApiUrl').value = apiUrl;
    $('inputWebUrl').value = webUrl;
    updateApiModeBadge(apiUrl);

    if (s.manualJd) {
      $('inputManualJd').value = s.manualJd;
      const w = countWords(s.manualJd);
      $('manualJdCount').textContent = `${w} word${w === 1 ? '' : 's'}`;
    }
    if (s.manualTitle) {
      $('inputManualTitle').value = s.manualTitle;
    }
  } catch {
    $('inputApiUrl').value = API_DEFAULT;
    $('inputWebUrl').value = WEB_DEFAULT;
    updateApiModeBadge(API_DEFAULT);
  }
}

$('btnPresetCloud').addEventListener('click', () => {
  $('inputApiUrl').value = API_DEFAULT;
  setApiHint('Cloud endpoint selected. Click Save or Test.', '');
});

$('btnPresetLocal').addEventListener('click', () => {
  $('inputApiUrl').value = API_LOCAL;
  setApiHint('Local endpoint selected. Click Save or Test.', '');
});

$('btnWebLocal').addEventListener('click', () => {
  $('inputWebUrl').value = WEB_LOCAL;
});

function setApiHint(msg, mode) {
  const el = $('apiTestStatus');
  el.textContent = msg;
  el.className = 'field-hint' + (mode ? ' ' + mode : '');
}

async function checkBackendSilent() {
  const url = normalizeUrl($('inputApiUrl').value, API_DEFAULT);
  try {
    const res = await fetchWithTimeout(`${url}/`, {}, 4000);
    if (res.ok) setApiHint('Connected — backend API is online.', 'ok');
    else setApiHint(`Server responded with HTTP ${res.status}.`, 'err');
  } catch {
    const hint = /localhost|127\.0\.0\.1/i.test(url)
      ? 'Local server offline. Start FastAPI on :8001 or switch to Cloud.'
      : 'Could not reach backend at that URL.';
    setApiHint(hint, 'err');
  }
}

$('btnTestApi').addEventListener('click', async () => {
  const url = normalizeUrl($('inputApiUrl').value, API_DEFAULT);
  setApiHint('Checking connection…', '');
  $('btnTestApi').disabled = true;
  try {
    const res = await fetchWithTimeout(`${url}/`, {}, 5000);
    if (res.ok) setApiHint('Connected — backend API is online.', 'ok');
    else setApiHint(`Server responded with HTTP ${res.status}.`, 'err');
  } catch {
    const hint = /localhost|127\.0\.0\.1/i.test(url)
      ? 'Local server offline. Start FastAPI on :8001 or click Cloud.'
      : 'Could not reach backend at that URL.';
    setApiHint(hint, 'err');
  } finally {
    $('btnTestApi').disabled = false;
  }
});

$('btnSaveSettings').addEventListener('click', async () => {
  const apiUrl = normalizeUrl($('inputApiUrl').value, API_DEFAULT);
  const webUrl = normalizeUrl($('inputWebUrl').value, WEB_DEFAULT);
  $('inputApiUrl').value = apiUrl;
  $('inputWebUrl').value = webUrl;
  updateApiModeBadge(apiUrl);

  await chrome.storage.local.set({ apiUrl, webUrl });
  $('settingsSaved').hidden = false;
  showToast('Settings saved');
  checkBackendSilent();
  setTimeout(() => { $('settingsSaved').hidden = true; }, 2000);
});

// ══════════════════════════════════════════════════════════════
// RESUME VAULT (PDF Upload + Direct Paste Text)
// ══════════════════════════════════════════════════════════════
function setResumeMode(mode) {
  resumeMode = mode;
  const isPdf = mode === 'pdf';
  $('modePdfBtn').classList.toggle('active', isPdf);
  $('modePdfBtn').setAttribute('aria-selected', String(isPdf));
  $('modePasteBtn').classList.toggle('active', !isPdf);
  $('modePasteBtn').setAttribute('aria-selected', String(!isPdf));
  $('resumePdfWrap').hidden = !isPdf;
  $('resumePasteWrap').hidden = isPdf;
  $('uploadError').hidden = true;
  $('uploadSuccess').hidden = true;
}

$('modePdfBtn').addEventListener('click', () => setResumeMode('pdf'));
$('modePasteBtn').addEventListener('click', () => setResumeMode('paste'));

async function loadResumeStatus() {
  try {
    const { resumeText, resumeName } = await chrome.storage.local.get(['resumeText', 'resumeName']);
    const card = $('resumeStatus');
    const quickPill = $('resumeQuickPill');
    const dot = $('resumeTabDot');

    if (resumeText) {
      const name = resumeName || 'Saved Resume';
      const words = countWords(resumeText);
      card.classList.add('has-resume');
      $('resumeStatusTitle').textContent = name;
      $('resumeStatusText').textContent = `${words.toLocaleString()} words · ${resumeText.length.toLocaleString()} characters saved`;
      $('btnClearResume').hidden = false;
      dot.hidden = false;

      quickPill.textContent = name;
      quickPill.title = `Saved resume: ${name}`;
      quickPill.classList.add('ready');
      if (!$('inputResumePaste').value) {
        $('inputResumePaste').value = resumeText;
      }
    } else {
      card.classList.remove('has-resume');
      $('resumeStatusTitle').textContent = 'No resume saved';
      $('resumeStatusText').textContent = 'Upload a PDF or paste resume text once to reuse on every job.';
      $('btnClearResume').hidden = true;
      dot.hidden = true;

      quickPill.textContent = 'Upload resume';
      quickPill.title = 'Click to save your resume';
      quickPill.classList.remove('ready');
    }
  } catch (e) {
    console.error('Failed to load resume status:', e);
  }
}

$('btnSavePastedResume').addEventListener('click', async () => {
  const txt = $('inputResumePaste').value.trim();
  if (txt.length < 30) {
    showError('uploadError', 'Paste at least a short resume (30+ characters).');
    return;
  }
  $('uploadError').hidden = true;
  await chrome.storage.local.set({ resumeText: txt, resumeName: 'Pasted Resume' });
  $('uploadSuccess').textContent = `Saved ${countWords(txt).toLocaleString()} words.`;
  $('uploadSuccess').hidden = false;
  showToast('Resume saved');
  await loadResumeStatus();
});

const dz = $('dropZone');
dz.addEventListener('click', () => $('fileInput').click());
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', (e) => {
  e.preventDefault();
  dz.classList.remove('dragover');
  handleFile(e.dataTransfer.files[0]);
});
$('fileInput').addEventListener('change', (e) => {
  handleFile(e.target.files[0]);
  e.target.value = '';
});

async function handleFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    showError('uploadError', 'Only PDF files (.pdf) are supported.');
    return;
  }
  if (file.size > MAX_PDF_BYTES) {
    showError('uploadError', 'PDF exceeds the 10 MB size limit.');
    return;
  }

  $('uploadError').hidden = true;
  $('uploadSuccess').hidden = true;
  $('uploadProgress').hidden = false;
  $('progressFill').style.width = '12%';

  let pct = 12;
  const timer = setInterval(() => {
    pct = Math.min(pct + 14, 86);
    $('progressFill').style.width = pct + '%';
  }, 120);

  const { apiUrl } = await chrome.storage.local.get('apiUrl');
  const baseUrl = normalizeUrl(apiUrl, API_DEFAULT);
  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetchWithTimeout(`${baseUrl}/api/upload-resume`, { method: 'POST', body: form }, 25000);
    const data = await res.json().catch(() => null);
    clearInterval(timer);

    if (res.ok && data?.success && data?.text) {
      $('progressFill').style.width = '100%';
      await chrome.storage.local.set({ resumeText: data.text, resumeName: file.name });
      $('inputResumePaste').value = data.text;
      $('uploadSuccess').textContent = `Extracted ${Number(data.char_count || data.text.length).toLocaleString()} characters from "${file.name}".`;
      $('uploadSuccess').hidden = false;
      showToast('Resume saved');
      setTimeout(() => { $('uploadProgress').hidden = true; }, 500);
      await loadResumeStatus();
    } else {
      $('uploadProgress').hidden = true;
      showError('uploadError', data?.error || data?.detail || `Upload failed (HTTP ${res.status}).`);
    }
  } catch (err) {
    clearInterval(timer);
    $('uploadProgress').hidden = true;
    const msg = err?.name === 'AbortError'
      ? 'Upload timed out. Check backend connection or use Paste Text.'
      : `Could not reach backend at ${baseUrl}. You can also use Paste Text.`;
    showError('uploadError', msg);
  }
}

$('btnClearResume').addEventListener('click', async () => {
  await chrome.storage.local.remove(['resumeText', 'resumeName']);
  $('inputResumePaste').value = '';
  $('uploadSuccess').hidden = true;
  showToast('Resume removed');
  await loadResumeStatus();
});

// ══════════════════════════════════════════════════════════════
// JOB DETECTION (LinkedIn + JSON-LD across job boards)
// ══════════════════════════════════════════════════════════════
$('btnRefreshJob').addEventListener('click', async () => {
  const btn = $('btnRefreshJob');
  btn.classList.remove('spinning');
  void btn.offsetWidth;
  btn.classList.add('spinning');
  await detectJob(true);
});

async function detectJob(explicitScan = false) {
  let tab;
  try {
    const [t] = await chrome.tabs.query({ active: true, currentWindow: true });
    tab = t;
  } catch {
    setStatus('Idle', 'idle');
    syncAnalyzeButton();
    return;
  }

  const url = String(tab?.url || '');
  const isRestricted = !url || /^(chrome|edge|about|chrome-extension|brave):/i.test(url);
  if (isRestricted) {
    if (!lastResult) {
      $('jobTitle').textContent = 'No job page detected';
      $('jobSub').textContent = 'Open a job post or paste JD below';
    }
    setStatus('Idle', 'idle');
    syncAnalyzeButton();
    return;
  }

  const isLinkedInJobs = /linkedin\.com\/jobs/i.test(url);

  // Method 1: Message content script (on LinkedIn jobs)
  if (isLinkedInJobs) {
    try {
      const data = await chrome.tabs.sendMessage(tab.id, { type: 'GET_JOB_DATA' });
      if (data && (data.title || data.description)) {
        setJobDetected(data);
        return;
      }
    } catch {}
  }

  // Method 2: Inject direct scraper (works on LinkedIn + JSON-LD job boards on activeTab)
  if (isLinkedInJobs || explicitScan) {
    try {
      const [injected] = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: (allowGeneric) => {
          const clean = (raw) =>
            String(raw || '').replace(/\r/g, '').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim().slice(0, 15000);
          const q = (sels) => {
            for (const s of sels) {
              const el = document.querySelector(s);
              if (el) {
                const t = (el.innerText || el.textContent || '').trim();
                if (t) return t;
              }
            }
            return '';
          };
          // 1. LinkedIn selectors
          if (location.hostname.toLowerCase().includes('linkedin.com')) {
            const title = q([
              '.job-details-jobs-unified-top-card__job-title h1',
              '.job-details-jobs-unified-top-card__job-title a',
              '.job-details-jobs-unified-top-card__job-title',
              '.jobs-unified-top-card__job-title h1',
              '.jobs-unified-top-card__job-title',
              '.top-card-layout__title',
              '.topcard__title',
              '[data-view-name="job-title"]',
              'h1.t-24',
              'h1.t-20',
              'main h1',
              'h1',
            ]);
            const company = q([
              '.job-details-jobs-unified-top-card__company-name a',
              '.job-details-jobs-unified-top-card__company-name',
              '.job-details-jobs-unified-top-card__primary-description-container a',
              '.jobs-unified-top-card__company-name a',
              '.jobs-unified-top-card__company-name',
              '.topcard__org-name-link',
              'a[data-tracking-control-name="public_jobs_topcard-org-name"]',
              'a[href*="/company/"]',
            ]);
            let desc = q([
              '#job-details',
              '.jobs-description-content__text',
              '.jobs-description__content',
              '.jobs-box__html-content',
              '.jobs-description-content',
              '.jobs-description',
              'article[class*="description"]',
              '.show-more-less-html__markup',
              '.description__text',
              '[data-testid="expandable-text-box"]',
            ]);
            if (!desc) {
              desc = q(['.jobs-search__job-details--wrapper', '.jobs-search__job-details', '.jobs-details__main-content', '.job-view-layout']);
            }
            if (title || desc) {
              return {
                title: clean(title).split('\n')[0] || 'LinkedIn Job',
                company: clean(company).split('\n')[0] || 'LinkedIn',
                description: clean(desc || title),
                source: 'linkedin',
              };
            }
          }
          // 2. JSON-LD JobPosting (Indeed, Greenhouse, Lever, Workday, Naukri, Glassdoor, etc.)
          for (const sc of document.querySelectorAll('script[type="application/ld+json"]')) {
            try {
              const data = JSON.parse(sc.textContent || '');
              const nodes = Array.isArray(data) ? data : (Array.isArray(data?.['@graph']) ? data['@graph'] : [data]);
              for (const n of nodes) {
                if (!String(n?.['@type'] || '').toLowerCase().includes('jobposting')) continue;
                const d = document.createElement('div');
                d.innerHTML = String(n.description || '');
                const desc = clean(d.innerText || d.textContent || '');
                const title = String(n.title || '').trim();
                const comp = typeof n.hiringOrganization === 'string' ? n.hiringOrganization : (n.hiringOrganization?.name || '');
                if (title || desc) {
                  return {
                    title: title || 'Job Posting',
                    company: String(comp || '').trim() || location.hostname.replace(/^www\./, ''),
                    description: desc || title,
                    source: 'json-ld',
                  };
                }
              }
            } catch {}
          }
          // 3. Explicit user scan fallback on any careers page
          if (allowGeneric) {
            const h1 = q(['main h1', 'h1']);
            const body = clean(q(['main', 'article']) || document.body.innerText || '');
            if (body.length > 120) {
              return {
                title: clean(h1 || document.title).split('\n')[0].slice(0, 80) || 'Job Page',
                company: location.hostname.replace(/^www\./, ''),
                description: body,
                source: 'page',
              };
            }
          }
          return null;
        },
        args: [explicitScan],
      });
      if (injected?.result) {
        setJobDetected(injected.result);
        if (explicitScan) showToast('Job text captured');
        return;
      }
    } catch {}
  }

  // Method 3: LinkedIn page title fallback
  if (isLinkedInJobs && tab.title && tab.title.includes('|')) {
    const first = tab.title.split('|')[0].trim();
    if (first) {
      setJobDetected({ title: first, company: 'LinkedIn', description: first, source: 'title' });
      return;
    }
  }

  detectedJobData = null;
  if (!lastResult) {
    $('jobBanner').classList.remove('detected');
    $('jobTitle').textContent = isLinkedInJobs ? 'Job details not ready' : 'Not on LinkedIn Jobs';
    $('jobSub').textContent = isLinkedInJobs
      ? 'Refresh tab & tap scan, or paste JD below'
      : 'Tap scan icon on any job page, or paste JD below';
  }
  setStatus('Idle', 'idle');
  syncAnalyzeButton();
}

function setJobDetected(data) {
  detectedJobData = data;
  $('jobBanner').classList.add('detected');
  $('jobTitle').textContent = data.title || 'Job Posting';
  $('jobSub').textContent = data.company || 'Detected';
  if (lastResult && lastAnalyzedJobTitle && data.title && data.title !== lastAnalyzedJobTitle) {
    $('savedReportLabel').textContent = `Previous: ${lastAnalyzedJobTitle.slice(0, 22)} · tap Re-analyze`;
  }
  setStatus(lastResult ? 'Analyzed' : 'Ready', 'active');
  syncAnalyzeButton();
}

function setStatus(text, state) {
  const pill = $('statusPill');
  $('statusText').textContent = text;
  pill.className = 'status-pill' + (state === 'active' ? ' active' : state === 'offline' ? ' offline' : '');
}

// ══════════════════════════════════════════════════════════════
// LOADER
// ══════════════════════════════════════════════════════════════
function startLoader() {
  stopLoader();
  $('loader').hidden = false;
  $('loaderTime').textContent = '0.0s';
  $('loaderStep').textContent = 'Parsing job requirements and resume structure…';
  $('loaderBarFill').style.width = '18%';

  const start = performance.now();
  loaderTimer = setInterval(() => {
    $('loaderTime').textContent = ((performance.now() - start) / 1000).toFixed(1) + 's';
  }, 100);

  const stages = [
    { ms: 1200, pct: '42%', text: 'Mapping matched, missing, and bonus competencies…' },
    { ms: 2800, pct: '68%', text: 'Scoring fit with GPT-OSS 120B (Full Audit)…' },
    { ms: 4600, pct: '86%', text: 'Drafting prioritized action recommendations…' },
  ];
  loaderStepTimers = stages.map((st) =>
    setTimeout(() => {
      $('loaderBarFill').style.width = st.pct;
      $('loaderStep').textContent = st.text;
    }, st.ms)
  );
}

function stopLoader() {
  if (loaderTimer) {
    clearInterval(loaderTimer);
    loaderTimer = null;
  }
  loaderStepTimers.forEach(clearTimeout);
  loaderStepTimers = [];
  $('loader').hidden = true;
}

// ══════════════════════════════════════════════════════════════
// ANALYSIS (GPT-OSS 120B · Full Audit + Persistent Results)
// ══════════════════════════════════════════════════════════════
$('btnAnalyze').addEventListener('click', runAnalysis);
$('btnReanalyze').addEventListener('click', runAnalysis);

$('btnClearResult').addEventListener('click', async () => {
  lastResult = null;
  lastAnalyzedJobTitle = '';
  $('results').hidden = true;
  $('emptyHint').hidden = false;
  await chrome.storage.local.remove(['lastAnalysis', 'lastJobData', 'lastAnalyzedAt']).catch(() => {});
  setStatus(detectedJobData ? 'Ready' : 'Idle', detectedJobData ? 'active' : 'idle');
  syncAnalyzeButton();
});

async function runAnalysis() {
  const { resumeText, apiUrl } = await chrome.storage.local.get(['resumeText', 'apiUrl']);
  const baseUrl = normalizeUrl(apiUrl, API_DEFAULT);

  if (!resumeText) {
    switchTab('resume');
    showToast('Upload or paste your resume first');
    return;
  }

  const jobPayload = getActiveJobPayload() || (lastResult ? detectedJobData : null);
  if (!jobPayload) {
    showError('errorBox', 'No job detected yet. Open a job post or paste a job description above.');
    return;
  }

  $('errorBox').hidden = true;
  $('results').hidden = true;
  $('emptyHint').hidden = true;
  $('analyzeActionBlock').hidden = false;
  $('btnAnalyze').disabled = true;
  setStatus('Scanning', 'active');
  startLoader();

  try {
    const res = await fetchWithTimeout(
      `${baseUrl}/api/analyze`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          job_description: jobPayload.description || jobPayload.title,
          resume_text: resumeText,
          model: LOCKED_MODEL,
          depth: LOCKED_DEPTH,
          temperature: 0.1,
        }),
      },
      60000
    );
    const data = await res.json().catch(() => null);
    stopLoader();

    if (res.ok && data?.success && data?.result) {
      lastResult = data.result;
      lastAnalyzedJobTitle = jobPayload.title || '';
      const ts = new Date().toISOString();
      if (jobPayload.source === 'manual') {
        detectedJobData = jobPayload;
        $('jobBanner').classList.add('detected');
        $('jobTitle').textContent = jobPayload.title;
        $('jobSub').textContent = jobPayload.company;
        setManualMode(false);
      }
      await chrome.storage.local.set({
        lastAnalysis: data.result,
        lastJobData: jobPayload,
        lastAnalyzedAt: ts,
      }).catch(() => {});
      renderResults(data.result, ts);
      setStatus('Analyzed', 'active');
      syncAnalyzeButton();
      requestAnimationFrame(() => $('results').scrollIntoView({ behavior: 'smooth', block: 'start' }));
    } else {
      showError('errorBox', data?.error || data?.detail || `Analysis failed (HTTP ${res.status}).`);
      setStatus('Error', 'offline');
      syncAnalyzeButton();
    }
  } catch (err) {
    stopLoader();
    const isLocal = /localhost|127\.0\.0\.1/i.test(baseUrl);
    const msg = err?.name === 'AbortError'
      ? 'Analysis timed out after 60s. Please retry.'
      : isLocal
        ? `Cannot reach local backend at ${baseUrl}. Start FastAPI or switch to Cloud in Settings.`
        : `Cannot reach backend at ${baseUrl}. Check Settings.`;
    showError('errorBox', msg);
    setStatus('Offline', 'offline');
    syncAnalyzeButton();
  }
}

// ══════════════════════════════════════════════════════════════
// RESULTS RENDERING (44-tick SVG dial + safe textContent DOM)
// ══════════════════════════════════════════════════════════════
function renderResults(r, analyzedAtIso) {
  const pct = Math.min(100, Math.max(0, Math.round(Number(r.overall_match_percentage) || 0)));
  const matched = parseList(r.skills_matched);
  const missing = parseList(r.skills_missing);
  const extra = parseList(r.skills_extra);
  const recs = parseList(r.specific_recommendations);

  if (analyzedAtIso) {
    const dt = new Date(analyzedAtIso);
    $('savedReportLabel').textContent = `Saved ${dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  } else {
    $('savedReportLabel').textContent = 'Saved report';
  }

  const verdictText = pct >= 80 ? 'Strong Match' : pct >= 60 ? 'Moderate Match' : 'Needs Work';
  const verdictPill = $('verdictPill');
  verdictPill.textContent = verdictText;
  verdictPill.className = 'verdict-pill' + (pct >= 80 ? '' : pct >= 60 ? ' mid' : ' low');
  $('scoreVerdict').textContent = pct >= 80 ? 'Strong' : pct >= 60 ? 'Fair' : 'Gap';
  $('scoreProb').textContent = `Selection odds: ${r.selection_probability || 'Moderate'}`;

  drawSegmentedDial(pct);
  animateCountup($('scoreNum'), pct, '%');
  animateCountup($('statMatchedVal'), matched.length, '');
  animateCountup($('statMissingVal'), missing.length, '');
  animateCountup($('statExtraVal'), extra.length, '');

  renderChips('chipsMissing', missing, 'missing', 14);
  renderChips('chipsMatched', matched, 'matched', 14);
  $('matchedCountLabel').textContent = `${matched.length} total`;

  if (extra.length) {
    $('sectionExtra').hidden = false;
    renderChips('chipsExtra', extra, 'extra', 10);
    $('extraCountLabel').textContent = `${extra.length} total`;
  } else {
    $('sectionExtra').hidden = true;
  }

  const recList = $('recList');
  recList.textContent = '';
  recs.slice(0, 4).forEach((text, idx) => {
    const li = document.createElement('li');
    li.className = 'rec-item';

    const num = document.createElement('span');
    num.className = 'rec-num';
    num.textContent = String(idx + 1).padStart(2, '0');

    const body = document.createElement('span');
    body.textContent = text;

    li.appendChild(num);
    li.appendChild(body);
    recList.appendChild(li);
  });
  $('sectionRec').hidden = recs.length === 0;

  $('emptyHint').hidden = true;
  $('results').hidden = false;
  syncAnalyzeButton();
}

function drawSegmentedDial(pct) {
  const svg = $('dialSvg');
  const SVG_NS = 'http://www.w3.org/2000/svg';
  svg.textContent = '';

  const totalTicks = 44;
  const activeTicks = Math.round((pct / 100) * totalTicks);
  const cx = 74;
  const cy = 74;
  const rInner = 52;
  const rOuter = 64;

  for (let i = 0; i < totalTicks; i++) {
    const angleDeg = -90 + (i * 360) / totalTicks;
    const rad = (angleDeg * Math.PI) / 180;
    const line = document.createElementNS(SVG_NS, 'line');
    line.setAttribute('x1', (cx + rInner * Math.cos(rad)).toFixed(2));
    line.setAttribute('y1', (cy + rInner * Math.sin(rad)).toFixed(2));
    line.setAttribute('x2', (cx + rOuter * Math.cos(rad)).toFixed(2));
    line.setAttribute('y2', (cy + rOuter * Math.sin(rad)).toFixed(2));
    line.setAttribute('stroke-linecap', 'round');
    line.setAttribute('stroke-width', i < activeTicks ? '3.4' : '2.2');
    line.setAttribute('stroke', i < activeTicks ? (pct >= 60 ? '#2563eb' : '#0a0d14') : '#e6e8ec');
    svg.appendChild(line);
  }
}

function animateCountup(el, end, suffix) {
  const duration = 620;
  const start = performance.now();
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);

  function tick(now) {
    const p = Math.min((now - start) / duration, 1);
    el.textContent = Math.round(easeOut(p) * end) + suffix;
    if (p < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function renderChips(containerId, list, type, limit) {
  const el = $(containerId);
  el.textContent = '';

  if (!list.length) {
    const empty = document.createElement('span');
    empty.className = 'chip-empty';
    empty.textContent = 'None detected';
    el.appendChild(empty);
    return;
  }

  list.slice(0, limit).forEach((skill) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `chip ${type}`;
    btn.textContent = skill;
    btn.title = 'Click to copy';
    btn.addEventListener('click', () => copyText(skill, `Copied "${skill}"`));
    el.appendChild(btn);
  });
}

// ── Copy Summary & Open Full App ─────────────────────────────
$('btnCopySummary').addEventListener('click', () => {
  if (!lastResult) return;
  const pct = Number(lastResult.overall_match_percentage) || 0;
  const matched = parseList(lastResult.skills_matched);
  const missing = parseList(lastResult.skills_missing);
  const extra = parseList(lastResult.skills_extra);
  const recs = parseList(lastResult.specific_recommendations);

  const lines = [
    `# ${detectedJobData?.title || 'Job Match'} — ${pct}%`,
    ...(detectedJobData?.company ? [`Company: ${detectedJobData.company}`] : []),
    'Engine: GPT-OSS 120B · Full Audit',
    `Selection Odds: ${lastResult.selection_probability || 'N/A'}`,
    '',
    `## Matched (${matched.length})`,
    matched.map((s) => `- ${s}`).join('\n') || '_None_',
    '',
    `## Missing (${missing.length})`,
    missing.map((s) => `- ${s}`).join('\n') || '_None_',
    '',
    `## Bonus (${extra.length})`,
    extra.map((s) => `- ${s}`).join('\n') || '_None_',
    '',
    '## Recommendations',
    recs.map((r, i) => `${i + 1}. ${r}`).join('\n') || '_None_',
  ];
  copyText(lines.join('\n'), 'Copied summary');
});

$('btnOpenWeb').addEventListener('click', async () => {
  const { webUrl } = await chrome.storage.local.get('webUrl');
  const target = `${normalizeUrl(webUrl, WEB_DEFAULT)}/analyze`;
  if (chrome.tabs?.create) chrome.tabs.create({ url: target });
  else window.open(target, '_blank');
});

async function copyText(text, successMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(successMsg);
  } catch {
    showToast('Clipboard unavailable');
  }
}

// ── Error & Toast ────────────────────────────────────────────
function showError(id, msg) {
  const textEl = $(id + 'Text');
  if (textEl) textEl.textContent = msg;
  else $(id).textContent = msg;
  $(id).hidden = false;
}

function showToast(message) {
  const slot = $('toastSlot');
  slot.textContent = '';

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  slot.appendChild(toast);

  requestAnimationFrame(() => requestAnimationFrame(() => toast.classList.add('show')));
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => { slot.textContent = ''; }, 200);
  }, 2100);
}

// ══════════════════════════════════════════════════════════════
// INIT (restores persisted report + detects current tab)
// ══════════════════════════════════════════════════════════════
(async () => {
  $('onboardingOverlay').hidden = true;
  $('loader').hidden = true;

  await loadSettings();
  await loadResumeStatus();

  try {
    const saved = await chrome.storage.local.get(['lastAnalysis', 'lastJobData', 'lastAnalyzedAt']);
    if (saved.lastAnalysis) {
      lastResult = saved.lastAnalysis;
      lastAnalyzedJobTitle = saved.lastJobData?.title || '';
      if (saved.lastJobData) {
        detectedJobData = saved.lastJobData;
        $('jobBanner').classList.add('detected');
        $('jobTitle').textContent = saved.lastJobData.title || 'Saved Job';
        $('jobSub').textContent = saved.lastJobData.company || 'Previous scan';
      }
      renderResults(saved.lastAnalysis, saved.lastAnalyzedAt);
      setStatus('Analyzed', 'active');
    }
  } catch {}

  await detectJob(false);
})();
