"""Render the single-page demo from `outputs/demo/<topic>.json`.

Plain HTML + inline SVG, no build step and no external requests: the JSON is embedded,
so the file opens from disk.

One graph, two states (no tabs / no secondary diagrams):
  main   a clean flow of the key events along the story (topic representatives + top
         reported events, ordered by first-seen time), with a few key entity nodes
         attached locally; gray arrows are time order, not causal evidence.
  focus  click an event -> it sits in the middle with upstream on the left, downstream
         on the right, concurrent/contradict on top, and its entities below;
         click an entity / topic -> hub node with its events.
The right panel shows detail / evidence for the selected node.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from crawl_demo.sentiment import normalize_summary

TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --fg:#1d1f23; --muted:#747983; --line:#e7e9ee; --soft:#f7f8fa; --accent:#2655a8; }
* { box-sizing: border-box; }
html, body { margin:0; padding:0; }
body { font: 13.5px/1.6 -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; color:var(--fg); background:#fff; }
main { max-width: 1800px; margin: 0 auto; padding: 18px 22px 48px; }
header.top { display:flex; justify-content:space-between; align-items:flex-end; gap:20px; flex-wrap:wrap; margin-bottom:12px; }
h1 { font-size: 20px; margin:0 0 2px; font-weight:650; letter-spacing:.2px; }
.desc { color:var(--muted); font-size:12.5px; margin:0; }
.stats { display:flex; gap:8px; flex-wrap:wrap; }
.stat { border:1px solid var(--line); border-radius:10px; padding:6px 12px; min-width:126px; background:var(--soft); }
.stat b { display:block; font-size:17px; line-height:1.25; font-weight:650; }
.stat span { font-size:11.5px; color:var(--muted); }
.workspace { display:flex; gap:18px; align-items:flex-start; }
.canvas-col { flex:1 1 auto; min-width:0; }
.toolbar { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin:0 0 8px; font-size:12px; color:var(--muted); }
.back { font:inherit; padding:5px 11px; border:1px solid #d3d7de; border-radius:7px; background:#fff; color:var(--fg); cursor:pointer; }
.back:hover { background:var(--soft); }
.search-wrap { position:relative; }
#search { font:inherit; padding:5px 10px; border:1px solid #d3d7de; border-radius:7px; min-width:240px; background:#fff; color:var(--fg); }
#search-list { position:absolute; z-index:20; top:32px; left:0; width:340px; max-height:320px; overflow:auto; background:#fff;
               border:1px solid #d9dce2; border-radius:8px; box-shadow:0 8px 24px rgba(0,0,0,.1); display:none; }
#search-list .row { padding:6px 10px; cursor:pointer; border-bottom:1px solid #f0f1f4; }
#search-list .row:hover { background:var(--soft); }
#search-list .kind { color:var(--muted); font-size:11px; margin-right:6px; }
.legend { display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
.legend .item { display:inline-flex; align-items:center; gap:5px; }
.legend .line { width:20px; height:0; border-top:2px solid; display:inline-block; }
.legend .line.dash { border-top-style:dashed; }
.legend .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
.canvas-box { border:1px solid var(--line); border-radius:14px; background:#fcfcfd; padding:10px 8px 6px; }
#graph { width:100%; height:auto; display:block; }
#graph text { font-family: inherit; }
.detail { flex:0 0 340px; width:340px; border:1px solid var(--line); border-radius:14px; padding:14px 16px 18px;
          position:sticky; top:12px; max-height: calc(100vh - 24px); overflow:auto; background:#fff; }
.detail h2 { font-size:16px; margin:0 0 5px; line-height:1.4; font-weight:650; }
.detail h3 { font-size:12px; margin:15px 0 5px; color:var(--muted); font-weight:600; letter-spacing:.2px; }
.detail p { margin:4px 0; }
.muted { color:var(--muted); font-size:12px; }
.tag { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11.5px; border:1px solid var(--line);
       background:#fff; margin:0 5px 5px 0; }
.tag.click { cursor:pointer; }
.tag.click:hover { background:var(--soft); }
.quote { border-left:2.5px solid #dfe2e8; padding:1px 0 1px 8px; margin:5px 0; font-size:12px; color:#3a3d44; }
.rel { border:1px solid var(--line); border-radius:9px; padding:7px 9px; margin:6px 0; }
.rel .head { font-size:12.5px; line-height:1.55; }
.rel .q { font-size:11.5px; color:#444; border-left:2px solid var(--line); padding-left:7px; margin-top:4px; }
.rel .why { font-size:11px; color:var(--muted); margin-top:3px; }
.bar { display:flex; height:8px; border-radius:3px; overflow:hidden; background:#eee; min-width:100px; width:100%; }
.bar i { display:block; height:100%; }
.link-btn { cursor:pointer; color:var(--accent); }
.link-btn:hover { text-decoration:underline; }
.scroll-list { max-height:260px; overflow:auto; border:1px solid var(--line); border-radius:9px; padding:2px 0; }
.ev-row { padding:5px 9px; border-bottom:1px solid #f1f2f5; cursor:pointer; display:flex; gap:8px; align-items:baseline; }
.ev-row:last-child { border-bottom:0; }
.ev-row:hover { background:var(--soft); }
.ev-row .d { color:var(--muted); font-size:11px; white-space:nowrap; }
.ev-row .l { font-size:12px; }
.howto { margin:4px 0 0; padding-left:18px; font-size:12.5px; }
.howto li { margin:3px 0; }
#tip { position:fixed; z-index:30; max-width:420px; background:#fff; border:1px solid #cfd3da; border-radius:8px;
       padding:8px 10px; font-size:12px; box-shadow:0 6px 20px rgba(0,0,0,.13); pointer-events:none; display:none; }
#tip b { display:block; margin-bottom:3px; }
#tip .q { color:#333; border-left:2.5px solid var(--line); padding-left:7px; margin-top:5px; }
.hint { font-size:11.5px; color:var(--muted); margin-top:6px; }
details.foot { margin-top:18px; border-top:1px solid var(--line); padding-top:10px; }
details.foot summary { cursor:pointer; font-size:12.5px; color:var(--accent); }
.note { background:var(--soft); border:1px solid var(--line); border-radius:10px; padding:10px 14px; font-size:12.5px; margin-top:10px; }
.note ul { margin:0; padding-left:18px; }
.note li { margin:3px 0; }
.tail-wrap { max-height:280px; overflow:auto; border:1px solid var(--line); border-radius:8px; margin-top:8px; }
table { border-collapse:collapse; width:100%; font-size:12px; }
th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
th { position:sticky; top:0; background:#fafbfc; font-weight:600; }
.boot { margin: 16px 0; padding: 12px 16px; border: 1px solid #d9dde4; border-radius: 10px; background: #f7f8fa; color: #4b505a; font-size: 13px; }
.err { margin: 12px 0; padding: 10px 14px; border: 1px solid #e7b4b4; border-radius: 8px; background: #fff5f5; color: #a32323; font-size: 12.5px; white-space: pre-wrap; }
@media (max-width: 1100px) {
  .workspace { flex-direction:column; }
  .detail { width:100%; flex-basis:auto; position:static; max-height:none; }
}
</style>
</head>
<body>
<main>
  <div id="boot-message" class="boot">正在加载页面… 如果这行一直不消失，请用 Chrome / Edge / Safari 打开，并确认浏览器没有禁用 JavaScript。</div>
  <div id="err-msg" class="err" style="display:none"></div>
  <header class="top">
    <div>
      <h1>__TITLE__</h1>
      <p class="desc" id="desc"></p>
    </div>
    <div class="stats" id="cards"></div>
  </header>

  <div class="workspace">
    <div class="canvas-col">
      <div class="toolbar">
        <button id="back" class="back" style="display:none">← 返回主线</button>
        <div class="search-wrap">
          <input id="search" type="search" placeholder="搜事件 / 实体 / 议题…" autocomplete="off">
          <div id="search-list"></div>
        </div>
        <div class="legend" id="legend"></div>
      </div>
      <div class="canvas-box"><svg id="graph" preserveAspectRatio="xMidYMid meet"></svg></div>
      <div class="hint" id="hint"></div>
    </div>
    <aside class="detail" id="detail"></aside>
  </div>

  <details class="foot">
    <summary>数据说明与长尾事件</summary>
    <div class="note" id="notes"></div>
    <div style="display:flex;gap:10px;align-items:center;margin-top:10px;">
      <input id="tail-q" type="search" placeholder="搜长尾事件…" style="font:inherit;padding:4px 8px;border:1px solid #d3d7de;border-radius:6px;min-width:200px;">
      <span class="muted" id="tail-n"></span>
    </div>
    <div class="tail-wrap">
      <table><thead><tr><th style="width:90px">日期</th><th>事件</th><th style="width:70px">文档数</th></tr></thead><tbody id="tail-body"></tbody></table>
    </div>
  </details>
</main>
<div id="tip"></div>
<noscript><div class="boot">这个页面需要 JavaScript，请用 Chrome / Edge / Safari 打开。</div></noscript>
<script>
function showErr(msg) {
  var e = document.getElementById('err-msg');
  if (e) { e.style.display = 'block'; e.textContent = msg; }
  var b = document.getElementById('boot-message');
  if (b) b.style.display = 'none';
}
window.addEventListener('error', function (ev) {
  showErr('页面脚本出错' + (ev.lineno ? '（第 ' + ev.lineno + ' 行）' : ''));
});
window.addEventListener('unhandledrejection', function (ev) {
  ev.preventDefault();
  showErr('页面任务未完成。');
});
function toObj(entries) {
  var o = {};
  for (var i = 0; i < entries.length; i++) o[entries[i][0]] = entries[i][1];
  return o;
}
const D = __DATA__;
const NS = 'http://www.w3.org/2000/svg';
const $ = (s) => document.querySelector(s);
function S(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function H(tag, attrs, parent, text) {
  const e = document.createElement(tag);
  for (const k in attrs || {}) { if (k === 'class') e.className = attrs[k]; else e.setAttribute(k, attrs[k]); }
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const dayNum = (s) => { if (!s) return null; const t = Date.parse(String(s).slice(0, 10) + 'T00:00:00Z'); return isNaN(t) ? null : t / 86400000; };
const fmt = (s) => (s || '').slice(0, 10);
const esc = (s) => String(s || '').replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function clip(text, n) { const s = String(text || ''); return s.length > n ? s.slice(0, n - 1) + '…' : s; }
function wrap(text, per, lines) {
  const out = [], s = String(text || '');
  for (let i = 0; i < s.length && out.length < lines; i += per) out.push(s.slice(i, i + per));
  if (out.length === lines && s.length > per * lines) out[lines - 1] = out[lines - 1].slice(0, per - 1) + '…';
  return out;
}
function wrapTokens(text, maxW, fs, maxLines) {
  const s = String(text || '');
  const tokens = s.match(/[A-Za-z0-9]+(?:[.\-%][A-Za-z0-9]+)*|\s+|\S/g) || [];
  const lines = []; let cur = '', curW = 0;
  const push = () => { if (cur.trim()) lines.push(cur.replace(/\s+$/, '').replace(/^\s+/, '')); cur = ''; curW = 0; };
  for (const tok of tokens) {
    if (lines.length >= maxLines) break;
    if (/^\s+$/.test(tok)) { if (cur) { cur += ' '; curW += fs * 0.45; } continue; }
    const tw = strWidth(tok, fs);
    if (cur && curW + tw > maxW) {
      push();
      if (lines.length >= maxLines) break;
    }
    if (tw > maxW) {
      for (const ch of tok) {
        const cw = strWidth(ch, fs);
        if (cur && curW + cw > maxW) { push(); if (lines.length >= maxLines) break; }
        cur += ch; curW += cw;
      }
    } else { cur += tok; curW += tw; }
  }
  if (cur.trim() && lines.length < maxLines) lines.push(cur.replace(/\s+$/, '').replace(/^\s+/, ''));
  const consumed = lines.join('').replace(/\s/g, '').length;
  const total = s.replace(/\s/g, '').length;
  if (lines.length && consumed < total) {
    let last = lines[lines.length - 1];
    while (strWidth(last + '…', fs) > maxW && last.length > 1) last = last.slice(0, -1);
    lines[lines.length - 1] = last + '…';
  }
  return lines;
}
function strWidth(s, fs) {
  let w = 0;
  for (const ch of String(s || '')) w += (ch.charCodeAt(0) > 255 ? (fs || 11.5) : (fs || 11.5) * 0.58);
  return w;
}
function bar(parts, total) {
  const el = H('div', {class: 'bar'});
  parts.forEach(([n, color, name]) => { if (n) H('i', {style: `width:${(n / Math.max(1, total) * 100).toFixed(1)}%;background:${color}`, title: `${name} ${n}`}, el); });
  return el;
}

const REL_COLOR = {causes:'#c0392b', advances:'#2f6fb0', concurrent:'#8a8d94', contradicts:'#7b4fa0'};
const REL_NAME = {causes:'传导', advances:'递进', concurrent:'并行', contradicts:'对撞'};
const REL_DASH = {causes:false, advances:false, concurrent:true, contradicts:true};
const SENT_COLOR = {'正面':'#3a9a55','负面':'#cb4a4a','中性':'#a4a8ae'};
const STANCE_COLOR = {'支持':'#3a9a55','反对':'#cb4a4a','质疑':'#d9902f','中立':'#a4a8ae','与目标无关':'#d5d8dd'};
const ENT_COLOR = {'人物':'#3b6ea5', '机构':'#5b8c5a', '产品技术':'#8a6bb1', '政策文件':'#b88136'};
const LANE_COLOR = ['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f','#edc948','#b07aa1','#ff9da7','#9c755f','#a6a6a6','#7b8f3a','#c49c94'];
const TIME_COLOR = '#9aa1aa';

const EVENTS = (D.events || []).slice();
const EV = toObj(EVENTS.map((e) => [e.id, e]));
const CHAIN = D.chain || {nodes: [], edges: []};
const EDGES = (CHAIN.edges || []).filter((e) => EV[e.from_node] && EV[e.to_node]);
const TOPICS_ALL = ((D.topics || {}).topics) || [];
const TOPICS1 = TOPICS_ALL.filter((t) => t.level === 1);
const TOPIC_BY_ID = toObj(TOPICS_ALL.map((t) => [t.id, t]));
const FLOW_PATH = ((D.topics || {}).flow || {}).path || [];
const FLOW_BY_ID = toObj((((D.topics || {}).flow || {}).nodes || []).map((n) => [n.id, n]));
const ENTITIES = ((D.entities || {}).entities) || [];
const ENT = toObj(ENTITIES.map((x) => [x.id, x]));
const LANE_COLOR_MAP = toObj(TOPICS1.map((t, i) => [t.label, LANE_COLOR[i % LANE_COLOR.length]]));
const laneColor = (lane) => LANE_COLOR_MAP[lane] || '#9aa1aa';

const eventTime = (e) => {
  const t = dayNum((e.first_doc_time || e.date || '').slice(0, 10));
  return t === null ? 0 : t;
};
const eventTimeStr = (e) => String(e.first_doc_time || e.date || '');
const eventDate = (e) => fmt(e.first_doc_time || e.date || '');
const shortDate = (e) => eventDate(e).slice(5) || '—';

// 主线：议题演化路径上每个一级议题取代表事件，再用报道量最高的事件补齐到 12 个
const MAIN_LIMIT = 12;
const MAIN_EVENTS = (function () {
  const picked = [], seen = new Set();
  FLOW_PATH.forEach((tid) => {
    const topic = TOPIC_BY_ID[tid];
    if (!topic) return;
    const evs = (topic.events || []).filter((id) => EV[id] && !seen.has(id))
      .map((id) => EV[id]).sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0));
    if (evs.length) { picked.push(evs[0].id); seen.add(evs[0].id); }
  });
  EVENTS.slice().sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0)).forEach((e) => {
    if (picked.length >= MAIN_LIMIT || seen.has(e.id)) return;
    picked.push(e.id); seen.add(e.id);
  });
  return picked.map((id) => EV[id]).filter(Boolean).sort((a, b) => {
    const ta = eventTimeStr(a), tb = eventTimeStr(b);
    return ta.localeCompare(tb) || (b.doc_count || 0) - (a.doc_count || 0);
  });
})();
const MAIN_IDS = new Set(MAIN_EVENTS.map((e) => e.id));

// 主线上挂 6 个关键的实体节点（每个实体只出现一次，挂在它参与的主要事件上）
const PILLS = (function () {
  const used = new Set(), out = [];
  ENTITIES.slice().sort((a, b) => (b.event_count || 0) - (a.event_count || 0)).forEach((ent) => {
    if (out.length >= 6) return;
    const cands = (ent.events || []).filter((id) => MAIN_IDS.has(id)).map((id) => EV[id]).filter(Boolean);
    if (!cands.length) return;
    const free = cands.filter((e) => !used.has(e.id));
    const pick = (free.length ? free : cands).slice().sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0))[0];
    if (!pick || used.has(pick.id)) return;
    out.push({ent, eventId: pick.id}); used.add(pick.id);
  });
  return out;
})();
const PILL_BY_EVENT = toObj(PILLS.map((p) => [p.eventId, p]));

const state = {mode: 'main', id: null};   // mode: main | event | entity | topic
const tip = $('#tip');
function showTip(ev, html) { tip.innerHTML = html; tip.style.display = 'block'; moveTip(ev); }
function moveTip(ev) { tip.style.left = Math.max(8, Math.min(window.innerWidth - 440, ev.clientX + 14)) + 'px'; tip.style.top = Math.max(8, ev.clientY + 14) + 'px'; }
function hideTip() { tip.style.display = 'none'; }

// ---------- 头部 ----------
function renderHead() {
  const [start, end] = D.window || [];
  const range = start || end ? `　时间窗 ${fmt(start) || '不限'} → ${fmt(end) || '不限'}` : '';
  $('#desc').textContent = (D.description || '') + range + `　生成于 ${D.generated_at || ''}`;
  const st = D.stats || {}, rc = (CHAIN.coverage || {}).relation_counts || {};
  const l1 = TOPICS1.length, l2 = TOPICS_ALL.filter((t) => t.level === 2).length;
  const docs = (st.news_articles || {}).rows || 0, posts = (st.social_posts || {}).rows || 0, inter = (st.interactions || {}).rows || 0;
  const cards = [
    ['事件', EVENTS.length, `长尾另有 ${(D.tail || []).length} 个`],
    ['关系', EDGES.length, Object.keys(REL_NAME).map((k) => `${REL_NAME[k]} ${rc[k] || 0}`).join(' · ')],
    ['议题', l1 || '—', l1 ? `另有 ${l2} 个二级议题` : '未生成议题层'],
    ['文档', docs + posts + inter, `新闻 ${docs} · 帖子 ${posts} · 互动 ${inter}`],
  ];
  const host = $('#cards'); host.innerHTML = '';
  cards.forEach(([name, n, sub]) => {
    const c = H('div', {class: 'stat'}, host);
    H('b', {}, c, String(n)); H('span', {}, c, name + '　' + sub);
  });
}

function addMarkers(host) {
  const defs = S('defs', {}, host);
  const colors = {time: TIME_COLOR, ...REL_COLOR};
  Object.entries(colors).forEach(([key, color]) => {
    const m = S('marker', {id: 'arr-' + key, viewBox: '0 0 12 12', refX: 10.5, refY: 6, markerWidth: 8,
      markerHeight: 8, markerUnits: 'userSpaceOnUse', orient: 'auto-start-reverse'}, defs);
    S('path', {d: 'M0,0 L12,6 L0,12 z', fill: color}, m);
  });
}

// ---------- 通用节点 ----------
function drawEventBox(host, e, x, y, w, h, opt) {
  opt = opt || {};
  const g = S('g', {style: 'cursor:pointer'}, host);
  S('rect', {x, y, width: w, height: h, rx: 10, fill: opt.fill || '#fff',
    stroke: opt.stroke || '#d7dbe2', 'stroke-width': opt.strokeWidth || 1.15}, g);
  S('rect', {x: x + 1, y: y + 10, width: 4, height: h - 20, rx: 2, fill: laneColor(e.lane)}, g);
  const metaY = y + 15;
  const topicTxt = clip(e.lane || '未归类', opt.topicChars || 7);
  S('text', {x: x + 11, y: metaY, 'font-size': 10, fill: '#8a8f98'}, g, (opt.index ? opt.index + ' · ' : '') + topicTxt);
  S('text', {x: x + w - 10, y: metaY, 'text-anchor': 'end', 'font-size': 10, fill: '#9aa0a8'}, g,
    `${shortDate(e)}${opt.showDocs !== false ? ' · ' + (e.doc_count || 0) : ''}`);
  const fs = opt.fs || 12, lh = opt.lh || 15;
  const lines = wrapTokens(e.label, w - 22, fs, opt.lines || 2);
  const top = y + (opt.metaOffset || 30);
  lines.forEach((t, i) => S('text', {x: x + 11, y: top + i * lh, 'font-size': fs, fill: opt.fg || '#24272d',
    'font-weight': opt.weight || 400}, g, t));
  if (opt.onClick) g.addEventListener('click', opt.onClick);
  g.addEventListener('mouseenter', (ev) => {
    const ents = (e.entities || []).map((z) => z.name).join('、');
    showTip(ev, `<b>${esc(e.label)}</b>${eventDate(e)} ｜ ${e.doc_count} 篇文档 ｜ ${esc(e.lane || '')}`
      + (ents ? `<br><span class="muted">实体：${esc(ents)}</span>` : ''));
  });
  g.addEventListener('mousemove', moveTip);
  g.addEventListener('mouseleave', hideTip);
  return g;
}

function drawEntityPill(host, ent, x, y, opt) {
  opt = opt || {};
  const color = ENT_COLOR[ent.type] || '#888';
  const w = opt.w || Math.max(46, strWidth(ent.name, 10.5) + 24), h = 20;
  const g = S('g', {style: 'cursor:pointer'}, host);
  S('rect', {x, y, width: w, height: h, rx: 10, fill: '#fff', stroke: opt.stroke || color, 'stroke-width': opt.strokeWidth || 1.1}, g);
  S('circle', {cx: x + 10, cy: y + h / 2, r: 2.7, fill: color}, g);
  S('text', {x: x + 17, y: y + 13.5, 'font-size': 10.5, fill: '#2b2e34'}, g, clip(ent.name, opt.chars || 12));
  g.addEventListener('click', (ev) => { ev.stopPropagation(); if (opt.onClick) opt.onClick(); });
  g.addEventListener('mouseenter', (ev) => showTip(ev, `<b>${esc(ent.name)}</b><span class="muted">${esc(ent.type)} · ${ent.event_count} 个事件</span>`
    + (ent.aliases && ent.aliases.length ? `<br><span class="muted">别名：${esc(ent.aliases.join('、'))}</span>` : '')
    + (ent.roles && ent.roles.length ? `<br><span class="muted">角色：${esc(ent.roles.join('、'))}</span>` : '')));
  g.addEventListener('mousemove', moveTip);
  g.addEventListener('mouseleave', hideTip);
  return {x, y, w, h};
}

function curveH(x1, y1, x2, y2) {
  const dx = Math.max(26, Math.abs(x2 - x1) * 0.45);
  return `M${x1.toFixed(1)},${y1.toFixed(1)} C${(x1 + Math.sign(x2 - x1) * dx).toFixed(1)},${y1.toFixed(1)} ${(x2 - Math.sign(x2 - x1) * dx).toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`;
}
function cubicMid(x1, y1, c1x, c1y, c2x, c2y, x2, y2) {
  return [(x1 + 3 * c1x + 3 * c2x + x2) / 8, (y1 + 3 * c1y + 3 * c2y + y2) / 8];
}
function drawRelationEdge(host, e, x1, y1, x2, y2, label) {
  const color = REL_COLOR[e.relation] || '#888';
  const dx = Math.max(26, Math.abs(x2 - x1) * 0.45);
  const c1x = x1 + Math.sign(x2 - x1) * dx, c2x = x2 - Math.sign(x2 - x1) * dx;
  const d = `M${x1.toFixed(1)},${y1.toFixed(1)} C${c1x.toFixed(1)},${y1.toFixed(1)} ${c2x.toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`;
  const path = S('path', {d, fill: 'none', stroke: color, 'stroke-width': 1.8,
    'stroke-dasharray': REL_DASH[e.relation] ? '5 4' : '', opacity: 0.95}, host);
  if (e.directed) path.setAttribute('marker-end', `url(#arr-${e.relation})`);
  const q = (e.evidence_quotes || [])[0];
  const html = `<b>${REL_NAME[e.relation]} · ${e.directed ? '有向' : '无向'} · ${esc(e.confidence || '')}${e.conflict ? ' · 分歧' : ''}</b>`
    + `${esc((EV[e.from_node] || {}).label || e.from_node)} ${e.directed ? '→' : '—'} ${esc((EV[e.to_node] || {}).label || e.to_node)}`
    + `<br><span class="muted">共现文档 ${e.co_docs} 篇</span>`
    + (q ? `<div class="q">${esc(q.text)}</div>` : '') + (e.basis ? `<div class="muted" style="margin-top:4px">${esc(e.basis)}</div>` : '');
  path.addEventListener('mouseenter', (ev) => showTip(ev, html));
  path.addEventListener('mousemove', moveTip);
  path.addEventListener('mouseleave', hideTip);
  if (label) {
    const [mx, my] = cubicMid(x1, y1, c1x, y1, c2x, y2, x2, y2);
    const lw = REL_NAME[e.relation].length * 11 + 12;
    S('rect', {x: mx - lw / 2, y: my - 9, width: lw, height: 17, rx: 4, fill: '#fff', stroke: color, 'stroke-width': 1,
      style: 'pointer-events:none'}, host);
    S('text', {x: mx, y: my + 3.5, 'text-anchor': 'middle', 'font-size': 10, fill: color, style: 'pointer-events:none'}, host, REL_NAME[e.relation]);
  }
  return path;
}

// ---------- 主线图 ----------
const MAIN_COLS = 6;
function renderMain(host) {
  const W = 1144, nodeW = 170, nodeH = 68, gapX = 16, padX = 22, padTop = 26, rowGap = 114;
  const rows = Math.max(1, Math.ceil(MAIN_EVENTS.length / MAIN_COLS));
  const lastRowY = padTop + (rows - 1) * (nodeH + rowGap);
  const H = lastRowY + nodeH + 8 + 20 + 16;
  host.setAttribute('viewBox', `0 0 ${W} ${H}`);
  host.style.aspectRatio = `${W} / ${H}`;
  host.innerHTML = '';
  addMarkers(host);
  const pos = MAIN_EVENTS.map((e, i) => {
    const row = Math.floor(i / MAIN_COLS), c = i % MAIN_COLS;
    const col = row % 2 === 0 ? c : (MAIN_COLS - 1 - c);
    return {e, i, row, x: padX + col * (nodeW + gapX), y: padTop + row * (nodeH + rowGap), w: nodeW, h: nodeH};
  });
  const byId = toObj(pos.map((p) => [p.e.id, p]));
  // 时间顺序连线（灰色、不表示因果）
  for (let i = 0; i + 1 < pos.length; i++) {
    const a = pos[i], b = pos[i + 1];
    if (a.row === b.row) {
      const right = b.x > a.x;
      const x1 = right ? a.x + a.w : a.x, y1 = a.y + a.h / 2;
      const x2 = right ? b.x : b.x + b.w, y2 = b.y + b.h / 2;
      S('line', {x1, y1, x2: x2 - (right ? 2 : -2), y2, stroke: TIME_COLOR, 'stroke-width': 1.4,
        'marker-end': 'url(#arr-time)'}, host);
    } else {
      const x1 = a.x + a.w / 2, y1 = a.y + a.h;
      const x2 = b.x + b.w / 2, y2 = b.y;
      S('line', {x1, y1, x2, y2: y2 - 2, stroke: TIME_COLOR, 'stroke-width': 1.4, 'marker-end': 'url(#arr-time)'}, host);
    }
  }
  // 事件节点
  pos.forEach((p) => {
    drawEventBox(host, p.e, p.x, p.y, p.w, p.h, {
      index: p.i + 1,
      fs: 11.5, lh: 15, lines: 2, topicChars: 7,
      onClick: () => selectEvent(p.e.id),
    });
  });
  // 关键实体节点（挂在它参与的主线事件下方）
  PILLS.forEach((pill) => {
    const p = byId[pill.eventId];
    if (!p) return;
    const pw = Math.max(46, strWidth(pill.ent.name, 10.5) + 24);
    const px = p.x + Math.max(4, (p.w - pw) / 2);
    const py = p.y + p.h + 8;
    S('line', {x1: p.x + p.w / 2, y1: p.y + p.h, x2: px + pw / 2, y2: py, stroke: '#b3bfd0',
      'stroke-width': 1.1, 'stroke-dasharray': '3 3'}, host);
    drawEntityPill(host, pill.ent, px, py, {w: pw, onClick: () => selectEntity(pill.ent.id)});
  });
}

// ---------- 事件邻域图 ----------
function renderEventFocus(host, eid) {
  const e = EV[eid];
  const W = 1144, H = 524;
  host.setAttribute('viewBox', `0 0 ${W} ${H}`);
  host.style.aspectRatio = `${W} / ${H}`;
  host.innerHTML = '';
  addMarkers(host);
  const incident = EDGES.filter((x) => x.from_node === eid || x.to_node === eid);
  const rank = (a, b) => (b.co_docs || 0) - (a.co_docs || 0) || (b.confidence === 'high') - (a.confidence === 'high');
  const incoming = incident.filter((x) => x.directed && x.to_node === eid).sort(rank).slice(0, 5);
  const outgoing = incident.filter((x) => x.directed && x.from_node === eid).sort(rank).slice(0, 5);
  const undirected = incident.filter((x) => !x.directed).sort(rank).slice(0, 4);

  const cardW = 260, cardH = 56, gap = 12, centerY = 274;
  const leftX = 24, rightX = W - 24 - cardW, selW = 260, selH = 84;
  const selX = (W - selW) / 2, selY = centerY - selH / 2;
  // 标题
  if (incoming.length) S('text', {x: leftX, y: 98, 'font-size': 11, fill: '#8a8f98'}, host, '上游 · 指向本事件');
  else S('text', {x: leftX, y: centerY, 'font-size': 11, fill: '#b3b7bf'}, host, '没有上游事件');
  if (outgoing.length) S('text', {x: rightX, y: 98, 'font-size': 11, fill: '#8a8f98'}, host, '下游 · 本事件指向');
  else S('text', {x: rightX, y: centerY, 'font-size': 11, fill: '#b3b7bf'}, host, '没有下游事件');
  if (undirected.length) S('text', {x: W / 2, y: 25, 'text-anchor': 'middle', 'font-size': 11, fill: '#8a8f98'}, host, '同期 / 对撞（无向）');

  // 上游卡片 + 边
  const colStart = (n) => centerY - (n * cardH + (n - 1) * gap) / 2;
  incoming.forEach((edge, i) => {
    const y = colStart(incoming.length) + i * (cardH + gap);
    const other = EV[edge.from_node];
    const nx = leftX, ny = y;
    S('line', {x1: nx + cardW, y1: ny + cardH / 2, x2: selX - 2, y2: selY + selH / 2, stroke: 'transparent'}, host);
    const g = drawEventBox(host, other, nx, ny, cardW, cardH, {
      fs: 11.5, lh: 14, lines: 2, topicChars: 8,
      onClick: () => selectEvent(other.id),
    });
    drawRelationEdge(host, edge, nx + cardW, ny + cardH / 2, selX, selY + selH / 2, true);
  });
  // 下游卡片 + 边
  outgoing.forEach((edge, i) => {
    const y = colStart(outgoing.length) + i * (cardH + gap);
    const other = EV[edge.to_node];
    const nx = rightX, ny = y;
    drawRelationEdge(host, edge, selX + selW, selY + selH / 2, nx, ny + cardH / 2, true);
    drawEventBox(host, other, nx, ny, cardW, cardH, {
      fs: 11.5, lh: 14, lines: 2, topicChars: 8,
      onClick: () => selectEvent(other.id),
    });
  });
  // 无向（同期/对撞）卡片放在上方
  if (undirected.length) {
    const uw = 200, uh = 52, ug = 16;
    const total = undirected.length * uw + (undirected.length - 1) * ug;
    const ux0 = (W - total) / 2, uy = 36;
    undirected.forEach((edge, i) => {
      const otherId = edge.from_node === eid ? edge.to_node : edge.from_node;
      const other = EV[otherId];
      const ux = ux0 + i * (uw + ug);
      drawRelationEdge(host, edge, selX + selW / 2, selY, ux + uw / 2, uy + uh, true);
      drawEventBox(host, other, ux, uy, uw, uh, {
        fs: 10.5, lh: 12.5, lines: 2, topicChars: 6, showDocs: false, metaOffset: 27,
        onClick: () => selectEvent(otherId),
      });
    });
  }
  // 选中事件
  drawEventBox(host, e, selX, selY, selW, selH, {
    fs: 14, lh: 17, lines: 2, topicChars: 10, metaOffset: 32,
    fill: '#f7faff', stroke: '#1f2937', strokeWidth: 1.8, weight: 600,
  });
  // 涉及实体：选中事件下方的节点
  const ents = (e.entities || []).map((x) => ENT[x.id]).filter(Boolean);
  S('text', {x: 24, y: 466, 'font-size': 11, fill: '#8a8f98'}, host, '涉及实体');
  if (!ents.length) {
    S('text', {x: 24, y: 486, 'font-size': 11, fill: '#b3b7bf'}, host, '这个事件还没有抽到实体（抽取时网关超时）');
  } else {
    const pills = [];
    let totalW = 0;
    ents.forEach((ent) => {
      const w = Math.max(46, Math.min(180, strWidth(ent.name, 10.5) + 24));
      pills.push({ent, w}); totalW += w + 10;
    });
    totalW -= 10;
    let px = Math.max(24, (W - totalW) / 2);
    const py = 476;
    pills.forEach(({ent, w}) => {
      const role = ((e.entities || []).find((x) => x.id === ent.id) || {}).role || '';
      const ex = px + w / 2;
      S('path', {d: `M${(selX + selW / 2).toFixed(1)},${selY + selH} C${(selX + selW / 2).toFixed(1)},${(selY + selH + 12).toFixed(1)} ${ex.toFixed(1)},${(py - 12).toFixed(1)} ${ex.toFixed(1)},${py}`, fill: 'none', stroke: '#b3bfd0', 'stroke-width': 1.1, 'stroke-dasharray': '3 3'}, host);
      if (role) {
        const p = S('path', {d: `M${(selX + selW / 2).toFixed(1)},${selY + selH} C${(selX + selW / 2).toFixed(1)},${(selY + selH + 12).toFixed(1)} ${ex.toFixed(1)},${(py - 12).toFixed(1)} ${ex.toFixed(1)},${py}`, fill: 'none', stroke: 'transparent'}, host);
        p.addEventListener('mouseenter', (ev) => showTip(ev, `<b>${esc(ent.name)}</b>角色：${esc(role)}`));
        p.addEventListener('mousemove', moveTip); p.addEventListener('mouseleave', hideTip);
      }
      drawEntityPill(host, ent, px, py, {w, chars: 14, onClick: () => selectEntity(ent.id)});
      px += w + 10;
    });
  }
}

// ---------- 实体 / 议题 邻域图 ----------
function renderHubFocus(host, kind) {
  const W = 1144, H = 524;
  host.setAttribute('viewBox', `0 0 ${W} ${H}`);
  host.style.aspectRatio = `${W} / ${H}`;
  host.innerHTML = '';
  addMarkers(host);
  let hub, hubLabel, hubSub, events;
  if (kind === 'entity') {
    hub = ENT[state.id];
    if (!hub) return;
    hubLabel = hub.name; hubSub = `${hub.type} · ${hub.event_count} 个事件`;
    events = (hub.events || []).filter((id) => EV[id]).map((id) => EV[id])
      .sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0)).slice(0, 6)
      .sort((a, b) => eventTime(a) - eventTime(b));
  } else {
    const topic = TOPICS1.find((t) => t.label === state.id);
    if (!topic) return;
    hub = topic; hubLabel = topic.label; hubSub = `${(topic.events || []).length} 个事件`;
    events = (topic.events || []).filter((id) => EV[id]).map((id) => EV[id])
      .sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0)).slice(0, 6)
      .sort((a, b) => eventTime(a) - eventTime(b));
  }
  const hubX = 48, hubW = 200, hubH = 62, hubY = (H - hubH) / 2;
  const listX = 330, listW = 750, cardH = 54, gap = 10;
  const totalH = events.length * cardH + Math.max(0, events.length - 1) * gap;
  const y0 = Math.max(30, (H - totalH) / 2);
  // 连线（浅色虚线）
  events.forEach((e, i) => {
    const ey = y0 + i * (cardH + gap) + cardH / 2;
    const role = kind === 'entity' ? (((EV[e.id].entities || []).find((x) => x.id === hub.id) || {}).role || '') : '';
    const p = S('path', {d: `M${hubX + hubW},${hubY + hubH / 2} C${hubX + hubW + 40},${hubY + hubH / 2} ${listX - 40},${ey} ${listX},${ey}`, fill: 'none',
      stroke: '#b8c2d1', 'stroke-width': 1.15, 'stroke-dasharray': '3 3'}, host);
    p.addEventListener('mouseenter', (ev) => showTip(ev, `<b>${esc(hubLabel)}</b>${kind === 'entity' ? '参与' : '议题包含'}：${esc(e.label)}${role ? `<br><span class="muted">角色：${esc(role)}</span>` : ''}`));
    p.addEventListener('mousemove', moveTip); p.addEventListener('mouseleave', hideTip);
  });
  // 中心节点
  const g = S('g', {style: 'cursor:default'}, host);
  const border = kind === 'entity' ? (ENT_COLOR[hub.type] || '#888') : laneColor(hub.label);
  S('rect', {x: hubX, y: hubY, width: hubW, height: hubH, rx: 12, fill: '#fff', stroke: border, 'stroke-width': 1.6}, g);
  const hubLines = wrapTokens(hubLabel, 172, 13.5, 2);
  hubLines.forEach((t, i) => S('text', {x: hubX + 14, y: hubY + (hubLines.length === 1 ? 30 : 25 + i * 16), 'font-size': 13.5,
    fill: '#1f2937', 'font-weight': 600}, g, t));
  S('text', {x: hubX + 14, y: hubY + hubH - 8, 'font-size': 10, fill: '#8a8f98'}, g, hubSub);
  // 事件列表
  events.forEach((e, i) => {
    const ey = y0 + i * (cardH + gap);
    const role = kind === 'entity' ? (((e.entities || []).find((x) => x.id === hub.id) || {}).role || '') : '';
    const card = drawEventBox(host, e, listX, ey, listW, cardH, {
      fs: 12, lh: 14, lines: 1, topicChars: 9, metaOffset: 33,
      onClick: () => selectEvent(e.id),
    });
    if (kind === 'entity') {
      // 角色写在卡片左上/右上旁太挤，放在 tooltip；这张卡片本身 hover 已有事件信息
    }
  });
  if (!events.length) S('text', {x: listX, y: 260, 'font-size': 12, fill: '#b3b7bf'}, host, '没有相关事件');
}

// ---------- 渲染 ----------
function renderGraph() {
  hideTip();
  const host = $('#graph');
  if (state.mode === 'main') renderMain(host);
  else if (state.mode === 'event') renderEventFocus(host, state.id);
  else renderHubFocus(host, state.mode);
  $('#back').style.display = state.mode === 'main' ? 'none' : 'inline-block';
  const hints = {
    main: `主线 = ${MAIN_EVENTS.length} 个关键事件（按首篇报道时间从左到右、从上到下）。灰线只表示时间先后，不是因果；点事件看它的关系邻域，点人物/机构看它参与的事件。`,
    event: '中间是选中的事件；左边是上游（指向它），右边是下游（它指向），上方是同期/对撞；连线颜色区分关系类型，虚线是无向关系。',
    entity: '左边是选中的实体节点，右边是它参与的主要事件（最多 6 个）；详细列表在右侧面板。',
    topic: '左边是选中的议题，右边是它下面报道量最高的 6 个事件；详细列表在右侧面板。',
  };
  $('#hint').textContent = hints[state.mode] || '';
}

// ---------- 详情 ----------
function renderDetail() {
  const box = $('#detail'); box.innerHTML = '';
  if (state.mode === 'main') return renderMainDetail(box);
  if (state.mode === 'event') return renderEventDetail(box);
  if (state.mode === 'entity') return renderEntityDetail(box);
  return renderTopicDetail(box);
}

function renderMainDetail(box) {
  H('h2', {}, box, '事件演化主线');
  if (!MAIN_EVENTS.length) {
    H('p', {class: 'muted'}, box, '本次暂无可展示的事件。');
    return;
  }
  const selection = FLOW_PATH.length ? '优先取议题演化路径上的代表事件，再按报道量补齐' : '按报道量选取';
  H('p', {class: 'muted'}, box, `${MAIN_EVENTS.length} 个关键事件，${selection}，按首篇报道时间排列。`);
  H('p', {}, box, '灰线只表示时间先后，不是因果；点任意事件进入它的关系邻域，看有证据的传导 / 递进 / 并行 / 对撞关系。');
  if (PILLS.length) {
    H('h3', {}, box, '主线上的关键实体（点选查看）');
    const wrap = H('div', {}, box);
    PILLS.forEach((p) => {
      const sp = H('span', {class: 'tag click'}, wrap, `${p.ent.name} · ${p.ent.type}`);
      sp.addEventListener('click', () => selectEntity(p.ent.id));
    });
  }
  H('h3', {}, box, '怎么看');
  const ul = H('ul', {class: 'howto'}, box);
  [
    '点主线上的事件卡片：看它的上游 / 下游关系、原句、情感与热度',
    '点人物 / 机构节点：看它参与的事件',
    '用搜索框定位任意事件、人物或议题（包括没进主线的长尾事件）',
  ].forEach((t) => H('li', {}, ul, t));
  H('h3', {}, box, '范围');
  H('p', {class: 'muted'}, box, `事件表共 ${D.catalog ? D.catalog.event_count : '—'} 个事件；图谱取报道量前 ${EVENTS.length} 个，其中 ${MAIN_EVENTS.length} 个在主线。其余事件可通过搜索、事件邻域或实体/议题跳转看到。`);
}

function renderEventDetail(box) {
  const e = EV[state.id];
  if (!e) { H('p', {class: 'muted'}, box, '点主线上的事件。'); return; }
  H('h2', {}, box, e.label);
  H('p', {class: 'muted'}, box, `首篇报道 ${eventDate(e)}　最近提及 ${fmt(e.last_doc_time)}　${e.doc_count} 篇文档`);
  const tags = H('div', {}, box);
  const laneTag = H('span', {class: 'tag click'}, tags, e.lane || '未归类');
  laneTag.addEventListener('click', () => openTopicLabel(e.lane));
  (e.topics || []).forEach((t) => {
    if (t.label === e.lane) return;
    const span = H('span', {class: 'tag click'}, tags, t.label);
    span.addEventListener('click', () => {
      const topic = TOPIC_BY_ID[t.id];
      if (!topic) return;
      openTopicLabel(topic.level === 2 ? (((TOPIC_BY_ID[topic.parent] || {}).label) || topic.label) : topic.label);
    });
  });
  if ((e.entities || []).length) {
    H('h3', {}, box, '涉及的实体（点选看它参与的全部事件）');
    const wrap = H('div', {}, box);
    e.entities.forEach((x) => {
      const span = H('span', {class: 'tag click', title: x.role || ''}, wrap, `${x.name}${x.role ? ' · ' + x.role : ''}`);
      span.addEventListener('click', () => selectEntity(x.id));
    });
  }
  H('h3', {}, box, '这个事件的原句');
  const qs = e.quotes || [];
  if (!qs.length) H('p', {class: 'muted'}, box, '暂无可展示的原句。');
  qs.slice(0, 4).forEach((q) => {
    const d = H('div', {class: 'quote'}, box);
    d.appendChild(document.createTextNode(q.text + '　'));
    H('span', {class: 'muted'}, d, q.location || '');
  });

  const edges = EDGES.filter((x) => x.from_node === e.id || x.to_node === e.id)
    .filter((x) => x.confidence !== 'low' || !x.conflict)
    .sort((a, b) => (b.co_docs || 0) - (a.co_docs || 0));
  H('h3', {}, box, `关系（共 ${edges.length} 条有向/无向证据边）`);
  edges.slice(0, 10).forEach((x) => {
    const other = x.from_node === e.id ? x.to_node : x.from_node;
    const dir = x.directed ? (x.from_node === e.id ? '→' : '←') : '—';
    const row = H('div', {class: 'rel'}, box);
    const head = H('div', {class: 'head'}, row);
    H('span', {class: 'tag', style: `border-color:${REL_COLOR[x.relation]};color:${REL_COLOR[x.relation]}`}, head, REL_NAME[x.relation]);
    const link = H('span', {class: 'link-btn'}, head, ` ${dir} ${(EV[other] || {}).label || other}　`);
    link.addEventListener('click', () => selectEvent(other));
    H('span', {class: 'muted'}, head, `共现 ${x.co_docs} 篇 · ${x.confidence || ''}${x.conflict ? ' · 分歧' : ''}`);
    if (x.evidence_quotes && x.evidence_quotes[0]) H('div', {class: 'q'}, row, x.evidence_quotes[0].text);
    if (x.basis) H('div', {class: 'why'}, row, x.basis);
  });
  if (edges.length > 10) H('p', {class: 'muted'}, box, `还有 ${edges.length - 10} 条关系，图上只画了共现最高的若干条。`);

  const sent = ((D.sentiment || {}).by_event || {})[e.id];
  H('h3', {}, box, '社媒情感与立场');
  if (D.sentiment && D.sentiment.target) H('p', {class: 'muted'}, box, `分析目标：${D.sentiment.target}`);
  if (!sent) H('p', {class: 'muted'}, box, '这个事件暂无已标注的社媒样本。');
  else {
    H('p', {class: 'muted'}, box, `样本 ${sent.n} 条`);
    box.appendChild(bar(Object.entries(sent.sentiment).map(([k, v]) => [v, SENT_COLOR[k] || '#999', k]), sent.n));
    H('p', {class: 'muted'}, box, Object.entries(sent.sentiment).map(([k, v]) => `${k} ${v}`).join(' · '));
    box.appendChild(bar(Object.entries(sent.stance).map(([k, v]) => [v, STANCE_COLOR[k] || '#bbb', k]), sent.n));
    H('p', {class: 'muted'}, box, Object.entries(sent.stance).map(([k, v]) => `${k} ${v}`).join(' · '));
  }

  H('h3', {}, box, '前后两周的社媒主帖热度');
  const days = (D.heat || {}).days || [], day = dayNum(eventDate(e));
  const series = (D.heat || {}).series || {};
  const posts = Object.keys(series).filter((key) => key !== 'news' && !key.startsWith('inter_'));
  const axis = days.map((date, k) => ({date, count: posts.reduce((sum, key) => sum + (series[key][k] || 0), 0)}))
    .filter((p) => day !== null && Math.abs(dayNum(p.date) - day) <= 14);
  const peak = Math.max(0, ...axis.map((p) => p.count));
  if (!peak) { H('p', {class: 'muted'}, box, '暂无对应日期的社媒主帖。'); return; }
  const w = 300, h = 60, pl = 2, pr = 2, pt = 4, pb = 14;
  const sv = S('svg', {viewBox: `0 0 ${w} ${h}`, width: w, height: h}, box);
  const bw = (w - pl - pr) / axis.length - 1;
  axis.forEach(({date, count: v}, k) => {
    const isEvent = date === eventDate(e);
    S('rect', {x: pl + k * (bw + 1), y: pt + (1 - v / peak) * (h - pt - pb), width: Math.max(1, bw), height: (v / peak) * (h - pt - pb),
      fill: isEvent ? '#c0392b' : '#b9cde6'}, sv);
  });
  S('text', {x: pl, y: h - 2, 'font-size': 9.5, fill: '#878b94'}, sv,
    `${axis[0].date} → ${axis[axis.length - 1].date}（红柱是首篇报道日，峰值 ${peak} 条/天）`);
}

function renderEntityDetail(box) {
  const ent = ENT[state.id];
  if (!ent) { H('p', {class: 'muted'}, box, '点图上的人物 / 机构节点。'); return; }
  H('h2', {}, box, ent.name);
  H('p', {class: 'muted'}, box, `${ent.type}　出现于 ${ent.event_count} 个事件`);
  if (ent.aliases && ent.aliases.length) H('p', {class: 'muted'}, box, '别名：' + ent.aliases.join('、'));
  if (ent.roles && ent.roles.length) H('p', {class: 'muted'}, box, '常见角色：' + ent.roles.join('、'));
  H('h3', {}, box, `参与的事件（${(ent.events || []).filter((id) => EV[id]).length}）`);
  const list = H('div', {class: 'scroll-list'}, box);
  (ent.events || []).filter((id) => EV[id]).map((id) => EV[id]).sort((a, b) => eventTime(a) - eventTime(b)).forEach((e) => {
    const row = H('div', {class: 'ev-row'}, list);
    const role = ((e.entities || []).find((x) => x.id === ent.id) || {}).role || '';
    H('span', {class: 'd'}, row, eventDate(e).slice(5));
    H('span', {class: 'l'}, row, e.label + (role ? `　· ${role}` : ''));
    row.addEventListener('click', () => selectEvent(e.id));
  });
}

function renderTopicDetail(box) {
  const t = TOPICS1.find((x) => x.label === state.id);
  if (!t) { H('p', {class: 'muted'}, box, '点主线事件上的议题标签或搜索议题。'); return; }
  const meta = FLOW_BY_ID[t.id] || {};
  H('h2', {}, box, t.label);
  if (t.description) H('p', {}, box, t.description);
  H('p', {class: 'muted'}, box, `${(t.events || []).length} 个事件 · 报道量合计 ${meta.doc_sum || '—'} · ${meta.start || '?'} ~ ${meta.end || '?'}`);
  if (t.children && t.children.length) {
    const kids = t.children.map((id) => TOPIC_BY_ID[id]).filter(Boolean).map((x) => x.label);
    if (kids.length) H('p', {class: 'muted'}, box, '二级议题：' + kids.join('、'));
  }
  H('h3', {}, box, '议题下的主要事件');
  const list = H('div', {class: 'scroll-list'}, box);
  (t.events || []).filter((id) => EV[id]).map((id) => EV[id]).sort((a, b) => (b.doc_count || 0) - (a.doc_count || 0)).slice(0, 30).forEach((e) => {
    const row = H('div', {class: 'ev-row'}, list);
    H('span', {class: 'd'}, row, eventDate(e).slice(5));
    H('span', {class: 'l'}, row, e.label + `（${e.doc_count}）`);
    row.addEventListener('click', () => selectEvent(e.id));
  });
}

// ---------- 选择 ----------
function renderAll() {
  renderGraph();
  renderDetail();
  renderLegend();
}
function goMain() { state.mode = 'main'; state.id = null; renderAll(); }
function selectEvent(id) { if (!EV[id]) return; state.mode = 'event'; state.id = id; renderAll(); }
function selectEntity(id) { if (!ENT[id]) return; state.mode = 'entity'; state.id = id; renderAll(); }
function openTopicLabel(label) {
  if (!TOPICS1.some((t) => t.label === label)) return;
  state.mode = 'topic'; state.id = label; renderAll();
}
function selectTopic(label) { openTopicLabel(label); }

function renderLegend() {
  const host = $('#legend'); host.innerHTML = '';
  const line = (color, dash, text) => {
    const it = H('span', {class: 'item'}, host);
    const l = H('span', {class: 'line' + (dash ? ' dash' : '')}, it);
    l.style.borderTopColor = color;
    it.appendChild(document.createTextNode(text));
  };
  if (state.mode === 'main') {
    line(TIME_COLOR, false, '时间顺序（不是因果）');
  } else if (state.mode === 'event') {
    Object.keys(REL_NAME).forEach((rel) => line(REL_COLOR[rel], REL_DASH[rel], REL_NAME[rel]));
    line('#b3bfd0', true, '实体');
  } else {
    line('#b8c2d1', true, state.mode === 'entity' ? '参与 / 角色' : '议题包含');
  }
}

function setupSearch() {
  const input = $('#search'), list = $('#search-list');
  const show = () => {
    const q = (input.value || '').trim().toLowerCase();
    list.innerHTML = '';
    if (!q) { list.style.display = 'none'; return; }
    const rows = [];
    EVENTS.forEach((e) => { if ((e.label || '').toLowerCase().includes(q)) rows.push(['事件', e.label, () => selectEvent(e.id)]); });
    ENTITIES.forEach((x) => { if ((x.name || '').toLowerCase().includes(q) || (x.aliases || []).some((a) => a.toLowerCase().includes(q))) rows.push([x.type, x.name, () => selectEntity(x.id)]); });
    TOPICS1.forEach((t) => { if ((t.label || '').toLowerCase().includes(q)) rows.push(['议题', t.label, () => selectTopic(t.label)]); });
    rows.slice(0, 12).forEach(([kind, label, fn]) => {
      const row = H('div', {class: 'row'}, list);
      H('span', {class: 'kind'}, row, kind);
      H('span', {}, row, label);
      row.addEventListener('mousedown', (ev) => { ev.preventDefault(); fn(); input.value = ''; list.style.display = 'none'; });
    });
    list.style.display = rows.length ? 'block' : 'none';
  };
  input.addEventListener('input', show);
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') { const first = list.querySelector('.row'); if (first) first.dispatchEvent(new MouseEvent('mousedown')); }
    if (ev.key === 'Escape') list.style.display = 'none';
  });
  input.addEventListener('blur', () => setTimeout(() => { list.style.display = 'none'; }, 120));
}

function renderNotes() {
  const st = D.stats || {}, rc = (CHAIN.coverage || {}).relation_counts || {};
  const box = $('#notes'), ul = H('ul', {}, box);
  [
    `语料：新闻 ${(st.news_articles || {}).rows || 0}（全文 ${st.news_full_text || 0}，${st.media_sources || 0} 个媒体源，覆盖 ${st.days_news || 0} 天）｜主帖 ${(st.social_posts || {}).rows || 0}（覆盖 ${st.days_posts || 0} 天）｜互动 ${(st.interactions || {}).rows || 0}。`,
    `过滤后保留：新闻 ${(st.news_articles || {}).keep || 0} ｜主帖 ${(st.social_posts || {}).keep || 0} ｜互动 ${(st.interactions || {}).keep || 0}。`,
    `主线包含 ${MAIN_EVENTS.length} 个关键事件；灰色连线只表示按首篇报道时间的先后，不是因果关系。`,
    `关系四类：` + Object.keys(REL_NAME).map((k) => `${REL_NAME[k]} ${rc[k] || 0}`).join(' ｜ ') + `；点事件后在邻域里看有证据的关系，规则和大模型不一致的标「分歧」。`,
    `数据范围受采集来源、时间窗和平台可见性限制；未采集到不代表没有发生。`,
    `新闻里有 ${((st.news_articles || {}).rows || 0) - (st.news_full_text || 0)} 条没有全文，不能当正文证据。`,
    D.sentiment ? `情感与立场：已标注 ${(D.sentiment.overall || {}).n || 0} 条社媒样本；新闻不打情感。` : '本次未生成情感与立场分析。',
    D.catalog ? `事件表共 ${D.catalog.event_count} 个事件${D.catalog.expand_merged ? `（已并入多轮扩展事件：合并 ${D.catalog.expand_merged.matched}、新增 ${D.catalog.expand_merged.added}）` : ''}；图谱取报道量前 ${EVENTS.length} 个。` : '',
  ].filter(Boolean).forEach((t) => H('li', {}, ul, t));
  const tail = D.tail || [], body = $('#tail-body'), q = $('#tail-q'), n = $('#tail-n');
  const fill = () => {
    body.innerHTML = '';
    const key = (q.value || '').trim().toLowerCase();
    const matched = tail.filter((t) => !key || (t.label || '').toLowerCase().includes(key));
    matched.slice(0, 150).forEach((t) => { const tr = H('tr', {}, body); H('td', {}, tr, t.date || '—'); H('td', {}, tr, t.label); H('td', {}, tr, String(t.doc_count)); });
    n.textContent = key ? `匹配 ${matched.length} 个（显示前 150）` : `共 ${tail.length} 个，显示前 150`;
  };
  q.addEventListener('input', fill); fill();
}

try {
  renderHead();
  renderNotes();
  setupSearch();
  $('#back').addEventListener('click', goMain);
  renderAll();
  var boot = document.getElementById('boot-message');
  if (boot) boot.style.display = 'none';
} catch (err) {
  showErr('页面初始化失败，请检查数据格式。');
}
</script>
</body>
</html>
"""


def render(data: dict) -> str:
    if data.get('sentiment'):
        data = {**data, 'sentiment': normalize_summary(data['sentiment'])}
    title = html.escape(f"{data['topic']} · 事件时序图谱")
    payload = json.dumps(data, ensure_ascii=False).replace('<', r'\u003c')
    before, after = TEMPLATE.split('__DATA__')
    return before.replace('__TITLE__', title) + payload + after


def main() -> None:
    parser = argparse.ArgumentParser(description='把 demo 数据渲染成单页 HTML')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--data', type=Path, help='默认 outputs/demo/<topic>.json')
    parser.add_argument('--out', type=Path, help='默认 outputs/demo/<topic>.html')
    args = parser.parse_args()
    data_path = args.data or Path('outputs/demo') / f'{args.topic}.json'
    data = json.loads(data_path.read_text(encoding='utf-8'))
    out = args.out or data_path.with_suffix('.html')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data), encoding='utf-8')
    print(json.dumps({'out': str(out), 'bytes': out.stat().st_size}, ensure_ascii=False))


if __name__ == '__main__':
    main()
