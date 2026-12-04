// shared by moments.html and questions.html: saving on this computer, downloading and loading a file
"use strict";
const $ = (id) => document.getElementById(id);
const Saved = {
  works: true,
  get(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); this.works = true; } catch { this.works = false; } },
};
const slug = (name) => name.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
function download(filename, data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
function pickFile(accept, use) {
  const i = document.createElement("input");
  i.type = "file"; i.accept = accept;
  i.onchange = () => i.files[0] && use(i.files[0]);
  i.click();
}
// the same shuffled order every time for the same name
function shuffled(list, seedText) {
  let s = 7;
  for (const c of seedText) s = (s * 31 + c.charCodeAt(0)) >>> 0;
  const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const out = list.slice();
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}
