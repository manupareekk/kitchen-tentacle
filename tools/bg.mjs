// Render the splat alone from a fixed camera: node tools/bg.mjs out.jpg px,py,pz,tx,ty,tz [fov] [w h]
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const [out, cam, fov = 50, w = 1080, h = 1920] = process.argv.slice(2);
const b = await puppeteer.connect({ browserURL: 'http://localhost:29229', defaultViewport: null });
const p = await b.newPage(); await p.bringToFront();
await p.setViewport({ width: +w, height: +h, deviceScaleFactor: 1 });
await p.goto(`http://localhost:5173/?onlysplat&cam=${cam}&fov=${fov}`, { waitUntil: 'domcontentloaded' });
await new Promise((r) => setTimeout(r, 15000));
await p.evaluate(() => { document.getElementById('ui').style.display = 'none'; });
let img; for (let k = 0; k < 2; k++) img = await p.evaluate(() => window.kt.snap(0.95));
fs.writeFileSync(out, Buffer.from(img.split(',')[1], 'base64'));
await p.close(); await b.disconnect(); console.log('wrote', out);
