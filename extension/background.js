// background.js — Service worker
// Electric-blue badge indicator + idempotent content script injection on LinkedIn job pages

const JOB_PATTERN = /linkedin\.com\/jobs\//i;

function updateBadge(tabId, url) {
  if (!tabId) return;
  if (url && JOB_PATTERN.test(url)) {
    chrome.action.setBadgeText({ text: ' ', tabId }).catch(() => {});
    chrome.action.setBadgeBackgroundColor({ color: '#2563eb', tabId }).catch(() => {});
  } else {
    chrome.action.setBadgeText({ text: '', tabId }).catch(() => {});
  }
}

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status !== 'complete' || !tab.url) return;
  updateBadge(tabId, tab.url);

  if (JOB_PATTERN.test(tab.url)) {
    chrome.scripting.executeScript({
      target: { tabId },
      files: ['content.js'],
    }).catch(() => {});
  }
});

chrome.tabs.onActivated.addListener(async ({ tabId }) => {
  try {
    const tab = await chrome.tabs.get(tabId);
    updateBadge(tabId, tab?.url || '');
  } catch {}
});

chrome.tabs.onRemoved.addListener((tabId) => {
  chrome.action.setBadgeText({ text: '', tabId }).catch(() => {});
});
