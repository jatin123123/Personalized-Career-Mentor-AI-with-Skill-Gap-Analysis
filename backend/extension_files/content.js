// content.js — Idempotent job posting scraper for LinkedIn (and JSON-LD fallback)
// Safe to re-inject across LinkedIn SPA navigations.

(function () {
  if (window.__resumeMatcherContentLoaded) return;
  window.__resumeMatcherContentLoaded = true;

  const MAX_DESC_LEN = 15000;

  function cleanText(raw) {
    return String(raw || '')
      .replace(/\r/g, '')
      .replace(/[ \t]+\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim()
      .slice(0, MAX_DESC_LEN);
  }

  function queryText(selectors) {
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el) {
        const txt = (el.innerText || el.textContent || '').trim();
        if (txt) return txt;
      }
    }
    return '';
  }

  function parseJsonLdJob() {
    const scripts = document.querySelectorAll('script[type="application/ld+json"]');
    for (const s of scripts) {
      try {
        const data = JSON.parse(s.textContent || '');
        const nodes = Array.isArray(data)
          ? data
          : Array.isArray(data?.['@graph'])
            ? data['@graph']
            : [data];
        for (const node of nodes) {
          const type = String(node?.['@type'] || '');
          if (!type.toLowerCase().includes('jobposting')) continue;
          const tmp = document.createElement('div');
          tmp.innerHTML = String(node.description || '');
          const desc = cleanText(tmp.innerText || tmp.textContent || '');
          const company =
            typeof node.hiringOrganization === 'string'
              ? node.hiringOrganization
              : node.hiringOrganization?.name || '';
          const title = String(node.title || '').trim();
          if (title || desc) {
            return {
              title: title || 'Job Posting',
              company: String(company || '').trim() || location.hostname.replace(/^www\./, ''),
              description: desc || title,
            };
          }
        }
      } catch {}
    }
    return null;
  }

  function scrapeJob() {
    const host = location.hostname.toLowerCase();

    // LinkedIn (classic + 2025/2026 unified/search/collections layouts)
    if (host.includes('linkedin.com')) {
      const title = queryText([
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

      const company = queryText([
        '.job-details-jobs-unified-top-card__company-name a',
        '.job-details-jobs-unified-top-card__company-name',
        '.job-details-jobs-unified-top-card__primary-description-container a',
        '.jobs-unified-top-card__company-name a',
        '.jobs-unified-top-card__company-name',
        '.topcard__org-name-link',
        '.top-card-layout__second-subline a',
        'a[data-tracking-control-name="public_jobs_topcard-org-name"]',
        'a[href*="/company/"]',
      ]);

      let description = queryText([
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

      if (!description) {
        description = queryText([
          '.jobs-search__job-details--wrapper',
          '.jobs-search__job-details',
          '.jobs-details__main-content',
          '.job-view-layout',
        ]);
      }

      if (title || description) {
        return {
          title: cleanText(title).split('\n')[0] || 'LinkedIn Job',
          company: cleanText(company).split('\n')[0] || 'LinkedIn',
          description: cleanText(description || title),
          source: 'linkedin',
        };
      }
    }

    // Structured JSON-LD works on guest LinkedIn, Indeed, Greenhouse, Lever, Workday, etc.
    const ld = parseJsonLdJob();
    if (ld) return { ...ld, source: 'json-ld' };

    return null;
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === 'GET_JOB_DATA') {
      sendResponse(scrapeJob());
    }
    return false;
  });
})();
