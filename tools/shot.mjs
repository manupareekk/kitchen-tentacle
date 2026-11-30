// node tools/shot.mjs <url> <out.png> [w h] [waitMs]
import puppeteer from 'puppeteer-core';
const [url, out, w = 1280, h = 800, wait = 8000] = process.argv.slice(2);
const browser = await puppeteer.connect({ browserURL: 'http://localhost:29229', defaultViewport: null });
const page = await browser.newPage();
await page.setViewport({ width: +w, height: +h });
page.on('console', (m) => { if (m.type() === 'error') console.log('console:', m.text()); });
page.on('pageerror', (e) => console.log('pageerror:', e.message));
await page.goto(url, { waitUntil: 'load' });
if (process.env.CMD) { await new Promise((r) => setTimeout(r, 4000)); await page.evaluate((c) => window.kt.send({ cmd: c }), process.env.CMD); }
await new Promise((r) => setTimeout(r, +wait));
await page.screenshot({ path: out });
await page.close(); await browser.disconnect();
