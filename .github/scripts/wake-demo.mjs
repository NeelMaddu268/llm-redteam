// Opens the hosted Streamlit demo in a headless browser. Community Cloud puts
// an app to sleep after 12 hours without visitors, so a regular visit keeps it
// awake. If it is already asleep, this presses the wake button and waits for
// the app to load. Exits non-zero if the app never comes up.
import { chromium } from 'playwright';

const DEMO = 'https://llm-redteam.streamlit.app/';

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(DEMO, { waitUntil: 'domcontentloaded', timeout: 60_000 });

  const wakeButton = page.locator('[data-testid="wakeup-button-viewer"]');
  const appContent = page
    .frameLocator('iframe[title="streamlitApp"]')
    .locator('[data-testid="stMarkdownContainer"]')
    .first();

  // Whichever shows up first: the sleep page's button or the running app.
  const state = await Promise.race([
    wakeButton.waitFor({ timeout: 60_000 }).then(() => 'asleep', () => null),
    appContent.waitFor({ timeout: 60_000 }).then(() => 'awake', () => null),
  ]);

  if (state === 'asleep') {
    console.log('Demo was asleep. Waking it.');
    await wakeButton.click();
  }

  await appContent.waitFor({ timeout: 300_000 });
  // Stay connected briefly so the visit counts as traffic.
  await page.waitForTimeout(15_000);
  console.log(state === 'asleep' ? 'Demo woke up and loaded.' : 'Demo was already awake.');
} finally {
  await browser.close();
}
