import hashlib
import html as html_lib
import json
import random
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.preprocessing import StandardScaler

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Mussoorie Vibe Engine",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================
# STREAMLIT CLOUD COMPATIBLE IFRAME HELPER
# =====================================================
def render_html(html_str, height=320):
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height)
    else:
        components.html(html_str, height=height)


# =====================================================
# GLOBAL THEME: SURREALIST CUBIST OBSERVATORY (MOBILE READY)
# =====================================================
def _make_stars(n=160, seed=11):
    rnd = random.Random(seed)
    parts = []
    for _ in range(n):
        parts.append(
            f"{rnd.randint(0, 100)}vw {rnd.randint(0, 100)}vh 0 {rnd.choice([0, 0, 1])}px "
            f"rgba(255,255,255,{rnd.uniform(0.25, 0.92):.2f})"
        )
    return ",".join(parts)


GLOBAL_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&family=Syne:wght@700;800&family=Caveat:wght@500;700&display=swap');

@property --ang { syntax: '<angle>'; inherits: true; initial-value: 0deg; }
@property --p { syntax: '<number>'; inherits: true; initial-value: 0; }

:root {
    --accent: #F59E0B;
    --bg: #06080F;
    --panel: rgba(18,24,34,0.84);
    --panel-solid: #121822;
    --line: #2A3646;
    --line-soft: #1D2633;
    --text: #F1F5F9;
    --muted: #94A3B8;
}

/* Fonts on text only; icon font preserved */
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, input, textarea,
button p, [data-testid="stCaptionContainer"], [data-baseweb="tab"], [data-baseweb="select"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
[data-testid="stIconMaterial"], span[class*="material-symbols"], .material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}

/* ---------- Surrealist World ---------- */
.stApp { background-color: var(--bg); color: var(--text); overflow-x: hidden; transition: background-color .5s ease; }
[data-testid="stAppViewContainer"] { background: transparent; }
.stApp::before {
    content: ""; position: fixed; top: 0; left: 0; width: 2px; height: 2px;
    border-radius: 50%; pointer-events: none; z-index: 0;
    box-shadow: __STARS__;
    animation: twinkle 6s ease-in-out infinite;
}
.stApp::after {
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .66;
    background:
        radial-gradient(760px 460px at 10% 8%, color-mix(in srgb, var(--accent) 26%, transparent), transparent 70%),
        radial-gradient(660px 460px at 92% 16%, rgba(56,189,248,0.16), transparent 70%),
        radial-gradient(800px 520px at 50% 106%, rgba(167,139,250,0.18), transparent 70%),
        conic-gradient(from 120deg at 82% 72%, transparent 0deg, color-mix(in srgb, var(--accent) 9%, transparent) 45deg, transparent 90deg);
    background-size: 140% 140%;
    animation: drift 18s ease-in-out infinite alternate;
}
[data-testid="stMain"], [data-testid="stHeader"] { position: relative; z-index: 1; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1rem; padding-bottom: 4.5rem; max-width: 1340px; }
[data-testid="stElementContainer"]:has(.accent-set) { display: none; }

::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: #2F3A48; border-radius: 8px; }

/* ---------- Keyframes ---------- */
@keyframes twinkle { 0%,100% { opacity: 1; } 50% { opacity: .45; } }
@keyframes drift { 0% { background-position: 0% 0%; } 100% { background-position: 100% 60%; } }
@keyframes fadeUp { 0% { opacity: 0; translate: 0 18px; } 100% { opacity: 1; translate: 0 0; } }
@keyframes slideIn { 0% { opacity: 0; translate: 26px 0; } 100% { opacity: 1; translate: 0 0; } }
@keyframes popIn { 0% { opacity: 0; scale: .86; } 100% { opacity: 1; scale: 1; } }
@keyframes floaty { 0%,100% { translate: 0 0; } 50% { translate: 0 -8px; } }
@keyframes barGrow { 0% { width: 0; } }
@keyframes ringFill { 0% { --p: 0; } }
@keyframes spinAng { to { --ang: 360deg; } }
@keyframes spinSlow { to { transform: rotate(360deg); } }
@keyframes spinRev { to { transform: rotate(-360deg); } }
@keyframes marqueeScroll { 0% { transform: translate3d(0, 0, 0); } 100% { transform: translate3d(-50%, 0, 0); } }
@keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
@keyframes wobble { 0%,100% { rotate: 0deg; } 25% { rotate: -6deg; } 75% { rotate: 6deg; } }

/* ---------- Top Dock ---------- */
.st-key-dock {
    position: sticky; top: 8px; z-index: 60;
    background: rgba(10,14,22,.82);
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--line);
    border-radius: 22px; padding: 8px 14px; margin-bottom: 12px;
    box-shadow: 0 16px 44px rgba(0,0,0,.48), inset 0 1px 0 rgba(255,255,255,.07);
    animation: fadeUp .5s ease-out;
}
[data-testid="stButtonGroup"] { gap: 6px; flex-wrap: wrap; }
[data-testid="stButtonGroup"] button {
    border-radius: 999px !important;
    background-color: #161F2A !important;
    border: 1px solid var(--line) !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    transition: transform .18s ease, border-color .18s ease, background-color .18s ease !important;
}
[data-testid="stButtonGroup"] button:hover { transform: translateY(-2px); border-color: var(--accent) !important; }
button[data-testid="stBaseButton-segmented_controlActive"],
button[data-testid="stBaseButton-pillsActive"] {
    background-color: color-mix(in srgb, var(--accent) 26%, #10161e) !important;
    border-color: var(--accent) !important;
    color: #fff !important;
    box-shadow: 0 0 24px color-mix(in srgb, var(--accent) 44%, transparent);
}
.stApp [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] > label {
    background-color: #161F2A; border: 1px solid var(--line); border-radius: 999px; padding: 5px 14px;
}

/* ---------- Infinite Marquee Ticker ---------- */
.ticker {
    position: relative; overflow: hidden; border-radius: 14px;
    border: 1px solid var(--line-soft);
    background: linear-gradient(90deg, rgba(12,17,24,.82), rgba(20,27,36,.72), rgba(12,17,24,.82));
    margin-bottom: 14px;
    -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 4%, #000 96%, transparent 100%);
    mask-image: linear-gradient(90deg, transparent 0%, #000 4%, #000 96%, transparent 100%);
}
.tk-track {
    display: flex; width: max-content; will-change: transform;
    animation: marqueeScroll 26s linear infinite !important;
}
.ticker:hover .tk-track { animation-play-state: paused !important; }
.tk-group { display: flex; align-items: center; flex-shrink: 0; }
.tk-item {
    padding: 8px 22px; font-size: .8rem; color: #CBD5E1; white-space: nowrap;
    display: inline-flex; align-items: center; gap: 6px;
}
.tk-item::after { content: "✦"; color: color-mix(in srgb, var(--accent) 60%, transparent); font-size: .62rem; margin-left: 16px; }
.tk-item b { color: var(--accent); font-weight: 700; }

.trip-fab {
    position: fixed; right: 18px; bottom: 18px; z-index: 80;
    background: linear-gradient(135deg, var(--accent), #FB923C);
    color: #1b1203; font-weight: 800; font-size: .88rem;
    padding: 10px 16px; border-radius: 999px;
    box-shadow: 0 12px 30px rgba(0,0,0,.45), 0 0 26px color-mix(in srgb, var(--accent) 45%, transparent);
    animation: floaty 3.2s ease-in-out infinite;
}

/* ---------- Section titles ---------- */
.sec { margin: 26px 0 4px 0; display: flex; align-items: center; gap: 12px; animation: fadeUp .5s ease-out; }
.sec h3 { margin: 0; padding: 0; font-family: 'Syne', 'Space Grotesk', Inter, sans-serif; font-size: 1.55rem; font-weight: 800; letter-spacing: -.01em; }
.sec::after { content: ""; flex: 1; height: 2px; border-radius: 2px; background: linear-gradient(90deg, var(--accent), #00F5D4, transparent); opacity: .65; }
.sec-note { color: var(--muted); font-size: .88rem; margin-bottom: 14px; }

/* ---------- Shared badges / bars ---------- */
.hub-badge { background:#132636; color:#38BDF8; border:1px solid #1E425E; font-size:.73rem; font-weight:600; padding:3px 10px; border-radius:999px; display:inline-block; margin-bottom:8px; }
.rating-badge { background:#2B2415; color:#FBBF24; border:1px solid #F59E0B; font-weight:700; font-size:.79rem; padding:3px 10px; border-radius:999px; white-space:nowrap; display:inline-block; }
.tag-container { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px 0; }
.tag-pill { background:#212B35; color:#CBD5E1; font-size:.72rem; padding:3px 10px; border-radius:999px; border:1px solid #334155; transition:transform .18s ease, color .18s ease, border-color .18s ease; }
.tag-pill:hover { transform: translateY(-2px); color:#fff; border-color: var(--accent); }
.bar-row { display:flex; align-items:center; gap:8px; margin:6px 0; font-size:.78rem; color:#CBD5E1; }
.bar-label { width:92px; flex:0 0 92px; }
.bar-track { flex:1; height:7px; background:#25303A; border-radius:4px; overflow:hidden; }
.bar-fill { height:100%; border-radius:4px; animation: barGrow .9s cubic-bezier(.2,.8,.2,1); box-shadow: 0 0 10px currentColor; }
.caution-box { background:#2A1D1B; border:1px solid #572B27; border-left:3px solid #F97316; border-radius:10px; padding:9px 12px; font-size:.81rem; color:#FED7AA; margin-top:12px; line-height:1.5; }

/* ---------- Surrealist Mountain Tarot Persona Banner ---------- */
.archetype {
    position: relative; display: flex; align-items: center; gap: 22px;
    padding: 20px 26px; margin: 14px 0 20px 0; border-radius: 24px;
    background: linear-gradient(125deg, color-mix(in srgb, var(--accent) 20%, #0F1520), #111824 55%, rgba(0,245,212,0.10));
    border: 1px solid color-mix(in srgb, var(--accent) 50%, var(--line));
    box-shadow: 0 20px 48px rgba(0,0,0,.42), inset 0 1px 0 rgba(255,255,255,.09);
    overflow: hidden; animation: fadeUp .5s ease-out;
}
.archetype::after {
    content: ""; position: absolute; right: -45px; top: -45px; width: 200px; height: 200px;
    background: conic-gradient(from 45deg, var(--accent), transparent, #00F5D4, transparent, #A78BFA);
    opacity: .16; border-radius: 50%; animation: spinSlow 16s linear infinite; pointer-events: none;
}
.arch-svg { flex: 0 0 78px; width: 78px; height: 78px; filter: drop-shadow(0 0 16px color-mix(in srgb, var(--accent) 50%, transparent)); }
.arch-kicker { font-size: .68rem; letter-spacing: .22em; text-transform: uppercase; color: var(--accent); font-weight: 800; }
.arch-title { font-family: 'Syne', 'Space Grotesk', sans-serif; font-size: 1.55rem; font-weight: 800; color: #F8FAFC; line-height: 1.15; margin: 3px 0 5px 0; }
.arch-desc { font-size: .9rem; color: #CBD5E1; line-height: 1.48; }
.arch-prophecy { margin-top: 6px; font-family: 'Caveat', cursive; font-size: 1.2rem; color: #FDE68A; }

/* ---------- Prismatic Tarot Trading Cards ---------- */
.tcard {
    --ang: 0deg; padding: 2.5px; border-radius: 24px; margin-bottom: 10px;
    background: conic-gradient(from var(--ang), var(--accent), #00F5D4, #A78BFA, #FF6B6B, #FFD166, var(--accent));
    animation: spinAng 5.5s linear infinite, fadeUp .65s ease-out both;
    transition: transform .28s cubic-bezier(.2,.8,.2,1), filter .28s ease;
}
.tcard:hover { transform: translateY(-8px) rotate(-.8deg) scale(1.015); filter: drop-shadow(0 24px 36px rgba(0,0,0,.58)); }
.tcard-in { position: relative; background: linear-gradient(165deg, #131B26, #0B1018); border-radius: 22px; padding: 18px 18px 16px 18px; overflow: hidden; height: 100%; }
.tcard-in::before {
    content: ""; position: absolute; top: 10px; right: 10px; width: 42px; height: 42px;
    border-top: 2px solid color-mix(in srgb, var(--accent) 50%, transparent);
    border-right: 2px solid color-mix(in srgb, var(--accent) 50%, transparent);
    border-top-right-radius: 12px; pointer-events: none;
}
.tcard-in::after {
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background: linear-gradient(115deg, transparent 30%, rgba(255,255,255,.10) 45%, transparent 60%);
    background-size: 250% 100%; animation: shimmer 4.5s linear infinite;
}
.tc-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.tc-medal { font-size: 2.1rem; animation: wobble 4s ease-in-out infinite; display:inline-block; }
.mring {
    --p: 0; width: 64px; height: 64px; border-radius: 50%;
    background: conic-gradient(#10B981 calc(var(--p) * 1%), #26313A 0);
    display:flex; align-items:center; justify-content:center;
    box-shadow: 0 0 18px rgba(16,185,129,.3);
    animation: ringFill 1.4s cubic-bezier(.2,.8,.2,1);
}
.mring span { width: 52px; height: 52px; border-radius: 50%; background:#0E141C; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:.84rem; color:#34D399; }
.tc-name { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:1.28rem; font-weight:800; line-height:1.18; margin:2px 0 4px 0; color:#F8FAFC; overflow-wrap:anywhere; }

/* ---------- Cubist Gallery Flip Cards (Discovery Lab) ---------- */
.flip { perspective: 1200px; height: 380px; margin-bottom: 10px; animation: fadeUp .6s ease-out both; }
.flip-inner { position: relative; width:100%; height:100%; transition: transform .72s cubic-bezier(.2,.8,.2,1); transform-style: preserve-3d; }
.flip:hover .flip-inner { transform: rotateY(180deg); }
.flip-face {
    position:absolute; inset:0; backface-visibility:hidden; -webkit-backface-visibility:hidden;
    border-radius:22px; overflow:hidden; border:1px solid var(--line); display:flex; flex-direction:column;
}
.flip-front { background: linear-gradient(165deg, #18222F, #0D131B); }
.flip-art { width: 100%; height: 118px; flex-shrink: 0; border-bottom: 1px solid rgba(255,255,255,.08); overflow: hidden; }
.flip-body { padding: 14px 18px 16px 18px; display: flex; flex-direction: column; flex: 1; }
.flip-back { background: linear-gradient(165deg, #0D131B, #192330); transform: rotateY(180deg); border-color: var(--accent); padding: 18px; }
.flip-name { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:1.22rem; font-weight:800; line-height:1.15; color:#F8FAFC; margin:2px 0 6px 0; overflow-wrap:anywhere; }
.flip-rate-row { display:flex; justify-content:space-between; align-items:flex-end; margin-top:auto; }
.flip-rate { font-size:1.7rem; font-weight:800; color:#FBBF24; line-height:1; }
.flip-hint { font-size:.68rem; color:var(--muted); letter-spacing:.1em; text-transform:uppercase; }

/* ---------- Surrealist Era Museum Card (Discover) ---------- */
.tl-rail { position:relative; display:flex; justify-content:space-between; align-items:flex-start; margin: 8px 6px 14px 6px; }
.tl-line { position:absolute; left:0; right:0; top:9px; height:3px; background:#26313A; border-radius:3px; }
.tl-fill { height:100%; background:linear-gradient(90deg,#00F5D4,#FFD166,#FF6B6B,#A78BFA,#38BDF8,#F472B6,#FB923C,#00F5D4); border-radius:3px; animation: barGrow .8s ease-out; }
.tl-node { position:relative; z-index:2; display:flex; flex-direction:column; align-items:center; gap:7px; min-width:0; }
.tl-dot { width:20px; height:20px; border-radius:50%; background:#1A222A; border:3px solid #3A4753; transition:all .25s ease; }
.tl-node.on .tl-dot { background:var(--c); border-color:#fff; box-shadow:0 0 0 6px color-mix(in srgb, var(--c) 28%, transparent), 0 0 22px var(--c); scale:1.18; }
.tl-lab { font-size:.7rem; color:#64748B; font-weight:700; white-space:nowrap; text-align:center; }
.tl-node.on .tl-lab { color:#fff; }

.era-shell {
    position: relative; padding: 4px; border-radius: 30px;
    background: linear-gradient(135deg, var(--accent-era, #F59E0B), rgba(255,255,255,0.06) 45%, color-mix(in srgb, var(--accent-era, #F59E0B) 48%, #A78BFA));
    box-shadow: 0 28px 64px rgba(0,0,0,.5);
}
.era {
    position:relative; display:grid; grid-template-columns: minmax(290px, 340px) 1fr; gap:36px; align-items:center;
    background: radial-gradient(circle at 12% 20%, color-mix(in srgb, var(--accent-era, #F59E0B) 15%, #111822), #0C121B 72%);
    border-radius:26px; padding:38px 44px; min-height:450px; overflow:hidden;
}
.era::before {
    content:""; position:absolute; left:-45px; top:-45px; width:220px; height:220px;
    border: 2px dashed color-mix(in srgb, var(--accent-era) 30%, transparent);
    border-radius: 38% 62% 55% 45% / 45% 40% 60% 55%;
    animation: spinSlow 28s linear infinite; pointer-events:none;
}
.era::after {
    content:""; position:absolute; right:-85px; bottom:-85px; width:340px; height:340px; border-radius:50%;
    background:radial-gradient(circle, var(--accent-era), transparent 68%); opacity:.16; pointer-events:none;
}
.anim-a { animation: slideIn .45s ease-out; }
.anim-b { animation: slideIn .45s ease-out; }
.era-big {
    position: relative; text-align: center; display: flex; flex-direction: column;
    align-items: center; justify-content: center; padding: 24px 12px;
}
.era-orbit {
    position: relative; width: 136px; height: 136px;
    display: flex; align-items: center; justify-content: center; margin-bottom: 14px;
}
.era-orbit::before {
    content: ""; position: absolute; inset: 0; border-radius: 50%;
    border: 2px solid color-mix(in srgb, var(--accent-era) 48%, transparent);
    border-top-color: #fff; animation: spinSlow 9s linear infinite;
}
.era-orbit::after {
    content: ""; position: absolute; inset: 12px; border-radius: 18px;
    border: 1.5px dashed color-mix(in srgb, var(--accent-era) 58%, transparent);
    animation: spinRev 14s linear infinite;
}
.era-emoji { font-size:4.2rem; display:inline-block; animation: floaty 4s ease-in-out infinite; position: relative; z-index: 2; }
.era-year {
    font-family:'Syne','Space Grotesk',Inter,sans-serif; font-weight:800; font-size:4.3rem; line-height:1.05; margin-top:4px;
    color:transparent; -webkit-text-stroke:2px var(--accent-era); letter-spacing:-.02em;
    white-space: nowrap;
    filter: drop-shadow(0 0 18px color-mix(in srgb, var(--accent-era) 30%, transparent));
}
.era-year.era-year-word {
    font-size: clamp(2.15rem, 3.1vw, 2.95rem);
    -webkit-text-stroke: 1.7px var(--accent-era);
    letter-spacing: -.01em;
}
.era-eyebrow { display:inline-block; font-size:.74rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:var(--accent-era); background:#111720; border:1px solid var(--line); padding:5px 12px; border-radius:999px; margin-bottom:12px; }
.era-title { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:2.1rem; font-weight:800; letter-spacing:-.02em; line-height:1.15; margin:0 0 12px 0; color:#F8FAFC; }
.era-body { font-size:1.03rem; color:#CBD5E1; line-height:1.7; margin:0 0 16px 0; }
.era-points { list-style:none; padding:0; margin:0 0 18px 0; }
.era-points li { position:relative; padding:10px 14px 10px 36px; margin-bottom:9px; background:rgba(15,21,29,.88); border:1px solid var(--line-soft); border-radius:12px; color:#E2E8F0; line-height:1.55; font-size:.95rem; animation: fadeUp .55s ease-out both; }
.era-points li:nth-child(1){animation-delay:.08s} .era-points li:nth-child(2){animation-delay:.16s} .era-points li:nth-child(3){animation-delay:.24s}
.era-points li::before { content:"◆"; position:absolute; left:14px; color:var(--accent-era); font-size:.75rem; top:13px; }
.era-footer { background:rgba(15,21,29,.92); border:1px solid var(--line-soft); border-left:4px solid var(--accent-era); border-radius:12px; padding:12px 16px; font-size:.9rem; color:#E2E8F0; }

/* ---------- Leaderboard ---------- */
.lb-row { display:grid; grid-template-columns:34px minmax(0,1.3fr) minmax(0,1.6fr) 62px; gap:14px; align-items:center; background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:10px 16px; margin-bottom:8px; animation: slideIn .5s ease-out both; transition:border-color .18s ease, transform .18s ease; }
.lb-row:hover { border-color: var(--accent); transform: translateX(4px); }
.lb-rank { width:30px; height:30px; border-radius:50%; background:#242D34; color:#FBBF24; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:.85rem; }
.lb-name { font-weight:700; color:#F8FAFC; font-size:.95rem; overflow-wrap:anywhere; }
.lb-hub { font-size:.74rem; color:#38BDF8; margin-top:2px; }
.lb-bar { height:9px; background:#29333B; border-radius:6px; overflow:hidden; }
.lb-fill { height:100%; border-radius:6px; background:linear-gradient(90deg,#10B981,#00F5D4); animation: barGrow 1s cubic-bezier(.2,.8,.2,1); }
.lb-score { font-weight:800; color:#34D399; text-align:right; font-size:.9rem; }

/* ---------- Hub portals ---------- */
.portals { display:flex; flex-wrap:wrap; gap:10px; margin: 4px 0 14px 0; }
.portal { padding:8px 16px; border-radius:999px; border:1px solid var(--line); background:#161D24; color:#94A3B8; font-size:.82rem; font-weight:600; transition: all .2s ease; }
.portal.on { color:#fff; border-color:var(--accent); background:color-mix(in srgb, var(--accent) 20%, #12181d); box-shadow:0 0 24px color-mix(in srgb, var(--accent) 40%, transparent); animation: popIn .4s ease-out; }

/* ---------- Boarding pass + tickets (My Trip) ---------- */
.bpass { display:grid; grid-template-columns: 1fr 150px; background: linear-gradient(135deg,#1B2630,#12181d); border:1px solid var(--line); border-radius:22px; overflow:hidden; margin-bottom:18px; animation: fadeUp .6s ease-out; box-shadow:0 20px 50px rgba(0,0,0,.4); }
.bp-main { padding:22px 26px; }
.bp-route { display:flex; align-items:center; gap:18px; margin-bottom:16px; flex-wrap:wrap; }
.bp-route small { display:block; font-size:.66rem; letter-spacing:.18em; color:var(--muted); }
.bp-route b { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:1.5rem; }
.bp-plane { font-size:1.6rem; color:var(--accent); animation: floaty 2.4s ease-in-out infinite; }
.bp-grid { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:12px; }
.bp-tile { background:#10161B; border:1px solid var(--line-soft); border-radius:12px; padding:10px 12px; animation: popIn .5s ease-out both; }
.bp-tile small { display:block; font-size:.66rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); }
.bp-tile b { font-size:1.25rem; font-weight:800; overflow-wrap:anywhere; }
.bp-stub { border-left:2px dashed #3A4753; background:#0E1419; display:flex; align-items:center; justify-content:center; padding:14px; }
.barcode { width:100%; height:92px; border-radius:4px; background: repeating-linear-gradient(90deg,#E2E8F0 0 2px,transparent 2px 5px,#E2E8F0 5px 6px,transparent 6px 10px,#E2E8F0 10px 13px,transparent 13px 15px); opacity:.85; }
.ticket { position:relative; display:grid; grid-template-columns: 1fr 130px; background:linear-gradient(135deg,#1A232B,#12181d); border:1px solid var(--line); border-radius:18px; margin-bottom:12px; transition: transform .2s ease, border-color .2s ease; animation: slideIn .5s ease-out both; }
.ticket:hover { transform: translateX(5px); border-color: var(--accent); }
.ticket::before, .ticket::after { content:""; position:absolute; right:118px; width:22px; height:22px; border-radius:50%; background:var(--bg); border:1px solid var(--line); z-index:2; }
.ticket::before { top:-12px; } .ticket::after { bottom:-12px; }
.tk-main { padding:16px 20px; min-width:0; }
.tk-name { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:1.2rem; font-weight:700; margin:2px 0 6px 0; color:#F8FAFC; overflow-wrap:anywhere; }
.tk-stub { border-left:2px dashed #3A4753; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:4px; padding:10px; }
.tk-seat { font-size:.64rem; letter-spacing:.16em; color:var(--muted); }
.tk-num { font-family:'Syne','Space Grotesk',Inter,sans-serif; font-size:2.2rem; font-weight:800; color:var(--accent); line-height:1; }
.tk-code { font-size:.8rem; font-weight:800; letter-spacing:.2em; color:#E2E8F0; }
.route-head { display:flex; align-items:center; gap:10px; margin:20px 0 10px 0; font-weight:700; letter-spacing:.14em; text-transform:uppercase; font-size:.8rem; color:var(--accent); }
.route-head::after { content:""; flex:1; border-top:2px dashed #34404A; }

/* ---------- Vintage Wax-Seal Postcards (Community) ---------- */
.postcard {
    position:relative; display:grid; grid-template-columns: 1fr 158px; gap:16px;
    background: #F4EBD3; color:#2B2417; border-radius:8px; padding:24px 22px 18px 24px; margin-bottom:20px;
    rotate: var(--rot, 0deg); box-shadow: 0 16px 34px rgba(0,0,0,.48);
    transition: rotate .25s ease, translate .25s ease; animation: fadeUp .6s ease-out both;
    background-image: repeating-linear-gradient(135deg, #D7453B 0 10px, #F4EBD3 10px 20px, #2E5AA8 20px 30px, #F4EBD3 30px 40px);
    background-size: 100% 7px; background-repeat: no-repeat; background-position: top;
}
.postcard:hover { rotate: 0deg; translate: 0 -6px; }
.pc-msg { font-family:'Caveat', cursive; font-size:1.55rem; line-height:1.25; color:#2B2417; overflow-wrap:anywhere; }
.pc-from { margin-top:12px; font-size:.74rem; color:#7A6A48; letter-spacing:.06em; }
.pc-right { border-left:2px solid #CDBE98; padding-left:14px; display:flex; flex-direction:column; align-items:center; gap:12px; }
.wax-seal {
    width: 68px; height: 68px; border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #E11D48, #9F1239 70%, #6B0B26);
    color: #FFE4E6; display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-weight: 800; font-size: .78rem; box-shadow: 0 4px 12px rgba(159,18,57,.45), inset 0 0 0 3px rgba(255,228,230,.25);
    rotate: 6deg;
}
.wax-seal big { font-family:'Syne',sans-serif; font-size: 1.25rem; line-height: 1; }
.postmark { width:104px; height:104px; border:2px double #6D5E3A; border-radius:50%; display:flex; align-items:center; justify-content:center; text-align:center; font-size:.62rem; letter-spacing:.06em; text-transform:uppercase; color:#6D5E3A; padding:10px; rotate:-12deg; opacity:.85; overflow-wrap:anywhere; }

/* ---------- Native widget polish ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    background-color:#18212B; color:#F1F5F9; border:1px solid #34404A; border-radius:12px; font-weight:600;
    transition: background-color .18s ease, border-color .18s ease, transform .18s ease, box-shadow .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    border-color: var(--accent); color: var(--accent); transform: translateY(-2px); box-shadow: 0 10px 22px rgba(0,0,0,.35);
}
[data-testid="stExpander"] { background: var(--panel); border:1px solid var(--line); border-radius:16px; }
[data-testid="stExpander"] summary { font-weight:600; }
[data-testid="stForm"] { background: var(--panel); border:1px solid var(--line); border-radius:20px; padding:20px; }
[data-testid="stAlert"] { border-radius:14px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:18px; }
.st-key-deck { background: var(--panel); border:1px solid var(--line); border-radius:22px; padding:18px 20px 8px 20px; animation: fadeUp .6s ease-out; box-shadow: 0 16px 40px rgba(0,0,0,.32); }
.st-key-deck [role="slider"] { background-color: var(--accent) !important; }
.st-key-filters { background: var(--panel); border:1px solid var(--line); border-radius:20px; padding:14px 18px; }
.st-key-filters [role="slider"] { background-color: var(--accent) !important; }

.app-footer { text-align:center; color:#64748B; font-size:.78rem; margin-top:40px; padding-top:16px; border-top:1px solid var(--line-soft); }

/* ---------- MOBILE & TOUCH OPTIMIZATIONS ---------- */
@media (max-width: 900px) {
    .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 0.6rem; }
    /* Unstick dock on mobile so stacked controls don't block the viewport */
    .st-key-dock { position: relative; top: 0; border-radius: 18px; padding: 10px 12px; }
    .trip-fab { right: 12px; bottom: 12px; font-size: .8rem; padding: 8px 14px; }
    /* Timeline rail: show active label only to prevent overlap */
    .tl-lab { display: none; }
    .tl-node.on .tl-lab { display: block; font-size: .72rem; margin-top: 2px; }
    .era { grid-template-columns: 1fr; gap: 18px; padding: 24px 20px; min-height: auto; }
    .era-big { padding: 10px 4px; }
    .era-orbit { width: 104px; height: 104px; margin-bottom: 10px; }
    .era-emoji { font-size: 3.1rem; }
    .era-year { font-size: 2.8rem; }
    .era-year.era-year-word { font-size: 2.15rem; }
    .era-title { font-size: 1.55rem; }
    .bpass { grid-template-columns: 1fr; } .bp-stub { display:none; }
    .bp-main { padding: 18px; }
    .bp-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
    .ticket { grid-template-columns: 1fr 90px; } .ticket::before, .ticket::after { right: 78px; }
    .tk-main { padding: 14px; }
    .postcard { grid-template-columns: 1fr; rotate: 0deg; }
    .pc-right { border-left:none; padding-left:0; flex-direction:row; justify-content:space-between; border-top:1px dashed #CDBE98; padding-top:12px; }
    .lb-row { grid-template-columns: 30px 1fr 58px; } .lb-bar { display:none; }
    .archetype { flex-direction: column; text-align: center; padding: 18px; gap: 12px; }
    .sec h3 { font-size: 1.3rem; }
}

/* Touch devices & narrow phones: fuse 3D flip cards into clean vertical cards (no hover needed) */
@media (hover: none), (max-width: 768px) {
    .flip { height: auto; perspective: none; }
    .flip-inner { transform: none !important; display: flex; flex-direction: column; }
    .flip-face { position: relative; inset: auto; backface-visibility: visible; -webkit-backface-visibility: visible; }
    .flip-front { border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0; }
    .flip-back { transform: none; border-top: 1px dashed var(--line); border-color: var(--line); border-top-left-radius: 0; border-top-right-radius: 0; padding: 12px 18px 16px 18px; }
    .flip-back .hub-badge, .flip-back .flip-name, .flip-hint { display: none; }
    .tcard:hover { transform: none; }
}
</style>"""

st.markdown(GLOBAL_CSS.replace("__STARS__", _make_stars()), unsafe_allow_html=True)

# =====================================================
# PRO-TIPS & PRESETS
# =====================================================
CAUTION_TIPS = {
    "Lambi Dehar Mines": "Use a sturdy vehicle for the rough final stretch; tunnels are unstable—stay outside and visit before dusk.",
    "Pari Tibba (Fairy Hill)": "Start early, wear gripping trekking shoes, and watch for sudden weather shifts on exposed ridges.",
    "Sisters Bazaar Haunted": "Explore only during daylight; watch for loose flooring and steep ruins.",
    "Mullingar Mansion": "Uneven stone steps and occasional monkey activity; best experienced in daylight.",
    "The Savoy Hotel": "Expect heavy Mall Road traffic and limited parking; walkways get slick in rain.",
    "Landour Graveyard": "Drive slowly on the steep narrow lane; watch for monkeys near the pine trail.",
    "Barlowganj Cemetery": "Stay on the paved path as mossy ground is uneven; avoid visiting after dark.",
    "Camel's Back Cemetery": "Exercise care on narrow paths and respect the gated heritage grounds.",
    "Jabarkhet Reserve": "Stay on marked conservation trails, wear sturdy shoes, and carry rain gear.",
    "Jharipani Falls": "Watch for slippery rocks and leeches on the steep trail during monsoon.",
    "Cloud’s End": "Stay behind railings near cliff drops; roads can get misty and slick.",
    "Kimadi Road": "Drive cautiously—frequent hairpin bends, cattle crossings, and monsoon landslide zones.",
    "Dhanaulti (Eco Park)": "Carry warm layers and water; sudden dense fog can reduce visibility.",
    "Kanatal": "Pack warm woolens; roads can be icy in winter and narrow in stretches.",
    "Bhadraj Temple": "Carry ample water and sturdy shoes for the long ridge trek; check weather before starting.",
    "Nag Tibba Trek": "Start early with layered clothing and rain gear; hire a local guide in winter snow.",
    "Nag Tibba (Base)": "Steep, narrow approach road; keep headlights ready for evening fog.",
    "Surkanda Devi Mandir": "Start early to beat ropeway queues and beware of monkeys near the temple steps.",
    "Dalai Hill": "Short steep climb with occasional monkeys; wear comfortable walking shoes.",
    "George Everest House": "Watch your footing on steep stairs and keep snacks tucked away from monkeys.",
    "Mall Road (Casual)": "Expect pedestrian-only hours and heavy crowds; watch for uneven pavements.",
    "Char Dukan": "Arrive before 9 AM for peaceful breakfast seating; parking is very tight.",
    "Lal Tibba": "Steep, narrow uphill lane—drive in low gear and keep food away from monkeys.",
    "Kellogg Church": "Limited roadside parking; use designated pull-outs on the Landour loop.",
    "St. Paul’s Church": "Located in a peaceful cantonment zone; watch for narrow steps and wet stone.",
    "Sisters Bazaar House": "Narrow cobbled lanes with local delivery traffic—best explored on foot.",
    "Camel's Back Road": "Monkeys can be assertive; keep food sealed during morning and sunset walks.",
    "Landour Clock Tower": "Heavy junction congestion; expect slow traffic and bustling pedestrian crowds.",
    "Gun Hill (Trolley)": "Check cable car operating hours in advance and expect long queues at sunset.",
    "Kempty Falls": "Wear non-slip footwear and avoid stepping into deep pools during heavy monsoon.",
    "Company Garden": "Keep snacks secured from monkeys; arrive early on weekends for easier parking.",
    "Bhatta Falls": "Rocks turn slippery after rain; take the ropeway if you want to skip the steep walk.",
    "Christ Church": "Limited parking near Library Chowk; best reached on foot from Mall Road.",
    "Mussoorie Lake": "Roadside stop with busy traffic—watch for wet rocks near the water's edge.",
    "Happy Valley": "Paths can be slick after rain; maintain quiet respect near monastery areas.",
    "Shedup Choephelling": "Narrow paved approach lane; avoid driving large SUVs up the final turn.",
    "Santura Devi Temple": "Steep hillside climb; carry water and watch for loose gravel on the road.",
    "Prakasheshwar Mandir": "Accessed via a steep turnoff on the Dehradun-Mussoorie highway; park carefully.",
    "Lake Mist": "Slippery stones near the stream and lake shore; ideal for a quick peaceful stop.",
    "Benog Sanctuary": "Wear trekking shoes and insect repellent; stay quiet for bird and wildlife spotting.",
    "Mossy Falls": "Wet, mossy boulders require careful footing; watch for leeches during rains.",
}

VIBE_PRESETS = {
    "Custom": None,
    "👻 Haunted & Spooky": {"Thrill": 8, "Seclusion": 8, "Driving Diff.": 6, "Crowd Density": 2, "w": (3.5, 3.0, 1.0, 2.0)},
    "🥾 Hidden Trekker": {"Thrill": 7, "Seclusion": 9, "Driving Diff.": 7, "Crowd Density": 2, "w": (2.5, 4.0, 1.5, 2.5)},
    "☕ Chill Heritage & Cafes": {"Thrill": 3, "Seclusion": 4, "Driving Diff.": 3, "Crowd Density": 5, "w": (1.5, 2.0, 2.5, 1.5)},
    "👨‍👩‍👧 Easy Family Drive": {"Thrill": 4, "Seclusion": 4, "Driving Diff.": 2, "Crowd Density": 6, "w": (1.5, 1.5, 4.0, 1.5)},
    "🌅 Peaceful Sunset & Views": {"Thrill": 5, "Seclusion": 7, "Driving Diff.": 4, "Crowd Density": 3, "w": (2.0, 3.5, 1.5, 2.5)},
}

PRESET_ACCENTS = {
    "Custom": "#F59E0B",
    "👻 Haunted & Spooky": "#A78BFA",
    "🥾 Hidden Trekker": "#34D399",
    "☕ Chill Heritage & Cafes": "#F59E0B",
    "👨‍👩‍👧 Easy Family Drive": "#38BDF8",
    "🌅 Peaceful Sunset & Views": "#FB923C",
}

HUB_PALETTE = ["#38BDF8", "#F59E0B", "#A78BFA", "#34D399", "#F472B6", "#FF6B6B"]

# =====================================================
# SESSION STATE INIT
# =====================================================
if "itinerary" not in st.session_state:
    st.session_state.itinerary = []

if "story_idx" not in st.session_state:
    st.session_state.story_idx = 0

if "last_page" not in st.session_state:
    st.session_state.last_page = "🏔️ Discover Mussoorie"

if "surprise_spot" not in st.session_state:
    st.session_state.surprise_spot = None

if "sky_hour" not in st.session_state:
    st.session_state.sky_hour = 18  # 18:00 = Winterline Magic Hour

if "weather_mode" not in st.session_state:
    st.session_state.weather_mode = "✨ Clear"

# =====================================================
# DATA LOADING (WITH ENCODING FIX)
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv("location_Data.csv")
    df["Name"] = (
        df["Name"]
        .astype(str)
        .str.replace("â€™", "’", regex=False)
        .str.strip()
    )
    df["Optimized Hub"] = df["Optimized Hub"].astype(str).str.strip()
    df["Caution"] = df["Name"].map(CAUTION_TIPS).fillna(
        "Check local weather before heading out and wear comfortable mountain footwear."
    )
    return df

locations_df = load_data()
HUB_COLORS = {h: HUB_PALETTE[i % len(HUB_PALETTE)] for i, h in enumerate(sorted(locations_df["Optimized Hub"].unique()))}

# =====================================================
# WEIGHTED KNN ENGINE (STRICTLY PRESERVED)
# =====================================================
class MussoorieVibeEngine:
    def __init__(self, df):
        self.df = df.copy()
        self.features = ["Thrill", "Seclusion", "Driving Diff.", "Crowd Density"]
        self.scaler = StandardScaler()
        self.df_scaled = self.df.copy()
        self.df_scaled[self.features] = self.scaler.fit_transform(self.df[self.features])

    def score_all(self, user_vibes, weights):
        user_input = pd.DataFrame(
            [[user_vibes[f] for f in self.features]], columns=self.features
        )
        user_scaled = self.scaler.transform(user_input)[0]
        weight_vector = np.array([weights[f] for f in self.features])

        weighted_data = self.df_scaled[self.features].values * weight_vector
        weighted_input = user_scaled * weight_vector

        distances = np.linalg.norm(weighted_data - weighted_input, axis=1)

        result_df = self.df.copy()
        result_df["match_score"] = (1 / (1 + distances)) * 100
        return result_df.sort_values(by="match_score", ascending=False)

# =====================================================
# PLAYABLE HERO: 24-HOUR SKY + LAYERED AUDIO MIXER + TOUCH PRISMS
# =====================================================
SCENE_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Syne:wght@700;800&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:100%;height:100%;overflow:hidden;background:transparent;font-family:Inter,sans-serif}
.wrap{position:absolute;inset:0;border-radius:24px;overflow:hidden;border:1px solid rgba(255,255,255,.16);cursor:crosshair}
canvas{position:absolute;inset:0;width:100%;height:100%}
.shade{position:absolute;inset:0;background:linear-gradient(180deg,transparent 18%,rgba(5,9,15,.88) 100%);pointer-events:none}
.hud{position:absolute;top:12px;right:14px;left:14px;display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;align-items:center;z-index:5}
.hud span,.hud button{background:rgba(8,13,22,.74);border:1px solid rgba(255,255,255,.18);color:#E2E8F0;font-size:.66rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;padding:5px 10px;border-radius:999px;backdrop-filter:blur(8px)}
.hud button{cursor:pointer;transition:all .18s ease}
.hud button:hover{border-color:__ACCENT__;color:__ACCENT__;transform:translateY(-1px)}
.hud button.on{background:rgba(0,245,212,.2);border-color:#00F5D4;color:#00F5D4;box-shadow:0 0 12px rgba(0,245,212,.3)}
.txt{position:absolute;left:28px;right:28px;bottom:20px;color:#fff;pointer-events:none}
.eb{font-size:.7rem;letter-spacing:.2em;text-transform:uppercase;color:__ACCENT__;font-weight:800;margin-bottom:5px}
.row{display:flex;align-items:center;gap:12px}
.ic{font-size:clamp(1.7rem,4.5vw,3.1rem);animation:fl 4s ease-in-out infinite}
h1{font-family:'Syne',Inter,sans-serif;font-size:clamp(1.45rem,4.2vw,2.95rem);line-height:1.05;letter-spacing:-.02em;background:linear-gradient(92deg,#fff 25%,__ACCENT__ 75%,#00F5D4);-webkit-background-clip:text;background-clip:text;color:transparent;overflow-wrap:anywhere}
p{margin-top:6px;color:#CBD5E1;font-size:clamp(.76rem,1.6vw,.96rem);max-width:740px;line-height:1.45}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.c{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.22);color:#F1F5F9;font-size:.68rem;font-weight:600;padding:3px 10px;border-radius:999px;backdrop-filter:blur(8px)}
@media (max-width:540px){
  .txt{left:16px;right:16px;bottom:14px}
  .hud{top:10px;right:10px;left:10px;gap:4px}
  .hud span,.hud button{font-size:.58rem;padding:4px 8px}
  .chips{margin-top:7px}
  .c{font-size:.62rem;padding:2px 8px}
}
@keyframes fl{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
</style></head><body>
<div class="wrap"><canvas id="c"></canvas><div class="shade"></div>
<div class="hud">
  <span>🕒 __CLOCK__</span>
  <button id="bChime" title="Synthesized pentatonic mountain chimes">🎵 Chimes</button>
  <button id="bWind" title="Synthesized pine ridge wind">🌬️ Wind</button>
  <button id="bRain" title="Synthesized monsoon rain">🌧️ Rain</button>
</div>
<div class="txt"><div class="eb">__EYEBROW__</div><div class="row"><span class="ic">__ICON__</span><h1>__TITLE__</h1></div><p>__SUB__</p><div class="chips">__CHIPS__</div></div></div>
<script>
(function(){
const CFG=__CFG__;
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
let W=0,H=0;
function rs(){const d=Math.min(window.devicePixelRatio||1,2);W=innerWidth;H=innerHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);}
rs();addEventListener('resize',rs);
let tx=0,mx=0,my=-1,pxm=-1;
addEventListener('mousemove',function(e){tx=e.clientX/W-.5;pxm=e.clientX;my=e.clientY;});

/* Layered Web Audio Himalayan Soundscape Mixer */
let actx=null,chimeOn=false,windOn=false,rainOn=false,chimeTimer=null,windNode=null,rainNode=null;
function ensureAudio(){if(!actx)actx=new (window.AudioContext||window.webkitAudioContext)();if(actx.state==='suspended')actx.resume();}
const notes=[261.63,293.66,329.63,392.00,440.00,523.25,587.33,659.25];
function playChime(){
  if(!chimeOn||!actx)return;
  const o=actx.createOscillator(),g=actx.createGain();
  o.type='sine';o.frequency.value=notes[Math.floor(Math.random()*notes.length)];
  const now=actx.currentTime;
  g.gain.setValueAtTime(0.0001,now);g.gain.exponentialRampToValueAtTime(0.04,now+0.12);g.gain.exponentialRampToValueAtTime(0.0001,now+2.5);
  o.connect(g);g.connect(actx.destination);o.start(now);o.stop(now+2.6);
}
function makeNoise(freq,q,gainVal){
  const buf=actx.createBuffer(1,actx.sampleRate*2,actx.sampleRate),d=buf.getChannelData(0);
  for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1;
  const src=actx.createBufferSource();src.buffer=buf;src.loop=true;
  const flt=actx.createBiquadFilter();flt.type='bandpass';flt.frequency.value=freq;flt.Q.value=q;
  const g=actx.createGain();g.gain.value=gainVal;
  src.connect(flt);flt.connect(g);g.connect(actx.destination);src.start();
  return src;
}
document.getElementById('bChime').onclick=function(e){
  e.stopPropagation();ensureAudio();chimeOn=!chimeOn;this.classList.toggle('on',chimeOn);
  if(chimeOn){playChime();chimeTimer=setInterval(playChime,2200);}else{clearInterval(chimeTimer);}
};
document.getElementById('bWind').onclick=function(e){
  e.stopPropagation();ensureAudio();windOn=!windOn;this.classList.toggle('on',windOn);
  if(windOn){windNode=makeNoise(340,1.6,0.06);}else if(windNode){windNode.stop();windNode=null;}
};
document.getElementById('bRain').onclick=function(e){
  e.stopPropagation();ensureAudio();rainOn=!rainOn;this.classList.toggle('on',rainOn);
  if(rainOn){rainNode=makeNoise(1400,0.7,0.035);}else if(rainNode){rainNode.stop();rainNode=null;}
};

const bursts=[];
const cols=[CFG.accent,'#00F5D4','#FF6B6B','#A78BFA','#FFD166','#38BDF8'];
function spawnBurst(cx,cy){
  if(chimeOn)playChime();
  for(let i=0;i<22;i++){
    const a=(Math.PI*2/22)*i+Math.random()*.3,sp=1.2+Math.random()*3.8;
    bursts.push({x:cx,y:cy,vx:Math.cos(a)*sp,vy:Math.sin(a)*sp,s:3+Math.random()*5,rot:Math.random()*6.28,vr:(Math.random()-.5)*.14,life:1,c:cols[i%cols.length],shape:i%3});
  }
}
cv.addEventListener('click',function(e){const r=cv.getBoundingClientRect();spawnBurst(e.clientX-r.left,e.clientY-r.top);});
cv.addEventListener('touchstart',function(e){if(e.touches.length){const r=cv.getBoundingClientRect();spawnBurst(e.touches[0].clientX-r.left,e.touches[0].clientY-r.top);}},{passive:true});

function mb(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const R=mb(29);
const stars=[];for(let i=0;i<150;i++)stars.push({x:R(),y:R()*.60,r:R()*1.5+.35,p:R()*6.28,s:R()*2+.6});
const parts=[];for(let i=0;i<72;i++)parts.push({x:R(),y:R(),p:R()*6.28,s:R()*.6+.3,r:R()*2.1+.8});
const runes=[];for(let i=0;i<9;i++)runes.push({x:.08+R()*.84,y:.12+R()*.42,sz:10+R()*16,sp:.2+R()*.4,p:R()*6.28,c:cols[i%cols.length]});
const L=[
{y:.59,c:['#2d4a6a','#152538'],a:[.11,.05,.025],f:[.0042,.011,.03],p:[1,2,3],d:.012,rim:.95,facet:true},
{y:.68,c:['#213854','#101c2c'],a:[.10,.055,.025],f:[.0036,.010,.027],p:[4,1,5],d:.025,rim:.65,facet:true},
{y:.78,c:['#16273c','#0b1522'],a:[.11,.055,.03],f:[.0031,.009,.024],p:[2,6,1],d:.045,rim:.4,facet:false},
{y:.87,c:['#0f1a28','#070d15'],a:[.11,.06,.03],f:[.0027,.008,.02],p:[5,3,2],d:.072,rim:.2,facet:false},
{y:.96,c:['#0a111a','#04080d'],a:[.10,.06,.03],f:[.0022,.007,.017],p:[3,5,4],d:.11,rim:0,facet:false}];
function ry(l,x,t){return H*l.y-(Math.sin(x*l.f[0]+l.p[0])*l.a[0]+Math.sin(x*l.f[1]+l.p[1]+t*.04)*l.a[1]+Math.sin(x*l.f[2]+l.p[2])*l.a[2])*H;}
function drawL(l,t){
  const off=mx*W*l.d;ctx.beginPath();ctx.moveTo(-10,H+6);
  const step=l.facet?28:7,pts=[];
  for(let x=-10;x<=W+30;x+=step){const y=ry(l,x-off,t);pts.push([x,y]);ctx.lineTo(x,y);}
  ctx.lineTo(W+30,H+6);ctx.closePath();
  const g=ctx.createLinearGradient(0,H*l.y-H*.22,0,H);g.addColorStop(0,l.c[0]);g.addColorStop(1,l.c[1]);
  ctx.fillStyle=g;ctx.fill();
  if(l.facet){
    ctx.strokeStyle='rgba(255,255,255,.07)';ctx.lineWidth=1;
    for(let i=0;i<pts.length-1;i+=2){
      const p1=pts[i],p2=pts[i+1];
      ctx.beginPath();ctx.moveTo(p1[0],p1[1]);ctx.lineTo((p1[0]+p2[0])/2,p1[1]+H*.16);ctx.lineTo(p2[0],p2[1]);ctx.stroke();
    }
  }
  if(l.rim){ctx.strokeStyle='rgba(255,255,255,'+(l.rim*.26)+')';ctx.lineWidth=1.2;ctx.stroke();}
}
let shoot=null,flash=0;
function frame(ts){const t=ts*.001;mx+=(tx-mx)*.05;
const sk=ctx.createLinearGradient(0,0,0,H);sk.addColorStop(0,CFG.sky_top);sk.addColorStop(.52,CFG.sky_mid);sk.addColorStop(1,CFG.sky_bot);ctx.fillStyle=sk;ctx.fillRect(0,0,W,H);
const hz=ctx.createRadialGradient(W*.5,H*.72,10,W*.5,H*.72,W*.62);hz.addColorStop(0,CFG.accent+'55');hz.addColorStop(1,'transparent');ctx.fillStyle=hz;ctx.fillRect(0,0,W,H);
if(CFG.star_alpha>0.05){
  for(const s of stars){
    const sx=s.x*W-mx*W*.012,sy=s.y*H;
    const a=(.35+.65*Math.abs(Math.sin(t*s.s+s.p)))*CFG.star_alpha;
    ctx.fillStyle='rgba(255,255,255,'+a+')';ctx.beginPath();ctx.arc(sx,sy,s.r,0,6.283);ctx.fill();
    if(pxm>=0&&Math.hypot(sx-pxm,sy-my)<95){
      ctx.strokeStyle='rgba(0,245,212,.25)';ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(sx,sy);ctx.lineTo(pxm,my);ctx.stroke();
    }
  }
}
const orbX=W*(0.12+CFG.orb_pos*0.76)-mx*W*.022;
const orbY=H*(0.52-Math.sin(CFG.orb_pos*Math.PI)*0.36);
const og=ctx.createRadialGradient(orbX,orbY,4,orbX,orbY,H*.34);og.addColorStop(0,CFG.orb_glow);og.addColorStop(1,'transparent');ctx.fillStyle=og;ctx.fillRect(0,0,W,H);
ctx.save();ctx.translate(orbX,orbY);ctx.rotate(t*.18);ctx.strokeStyle='rgba(255,255,255,.32)';ctx.lineWidth=1;ctx.setLineDash([5,6]);ctx.beginPath();ctx.arc(0,0,H*.082,0,6.283);ctx.stroke();ctx.restore();
ctx.fillStyle=CFG.orb_core;ctx.beginPath();ctx.arc(orbX,orbY,H*.046,0,6.283);ctx.fill();
for(const r of runes){
  const rx=r.x*W-mx*W*.03,ryp=r.y*H+Math.sin(t*r.sp+r.p)*10;
  ctx.save();ctx.translate(rx,ryp);ctx.rotate(t*.25*r.sp+r.p);ctx.strokeStyle=r.c;ctx.globalAlpha=.24;ctx.lineWidth=1.2;
  ctx.beginPath();ctx.moveTo(0,-r.sz);ctx.lineTo(r.sz*.85,r.sz*.65);ctx.lineTo(-r.sz*.85,r.sz*.65);ctx.closePath();ctx.stroke();
  ctx.restore();
}
if(CFG.star_alpha>0.5&&!shoot&&R()<.007)shoot={x:R()*W*.7,y:R()*H*.3,vx:7+R()*5,vy:2.5+R()*2,l:1};
if(shoot){const g=ctx.createLinearGradient(shoot.x,shoot.y,shoot.x-shoot.vx*10,shoot.y-shoot.vy*10);g.addColorStop(0,'rgba(255,255,255,'+shoot.l+')');g.addColorStop(1,'transparent');ctx.strokeStyle=g;ctx.lineWidth=2.2;ctx.beginPath();ctx.moveTo(shoot.x,shoot.y);ctx.lineTo(shoot.x-shoot.vx*10,shoot.y-shoot.vy*10);ctx.stroke();shoot.x+=shoot.vx;shoot.y+=shoot.vy;shoot.l-=.014;if(shoot.l<=0)shoot=null;}
if(CFG.winterline){
  const wl=ctx.createLinearGradient(0,H*.38,0,H*.72);wl.addColorStop(0,'rgba(167,139,250,0)');wl.addColorStop(.25,'rgba(167,139,250,.62)');wl.addColorStop(.45,'rgba(255,107,107,.7)');wl.addColorStop(.62,'rgba(245,158,11,.78)');wl.addColorStop(.8,'rgba(255,209,102,.55)');wl.addColorStop(1,'rgba(255,209,102,0)');
  ctx.globalAlpha=.55+.16*Math.sin(t*.6);ctx.fillStyle=wl;ctx.fillRect(0,H*.38,W,H*.34);ctx.globalAlpha=1;
}
drawL(L[0],t);drawL(L[1],t);drawL(L[2],t);drawL(L[3],t);drawL(L[4],t);
if(CFG.weather==='rain'){
  if(Math.random()<.004)flash=.32;
  if(flash>0){ctx.fillStyle='rgba(200,245,255,'+flash+')';ctx.fillRect(0,0,W,H);flash-=.025;}
  ctx.strokeStyle='rgba(160,235,245,.38)';ctx.lineWidth=1.1;
  for(const p of parts){const rx=(p.x*W+t*60)%W,ryp=(p.y*H+t*360*p.s)%H;ctx.beginPath();ctx.moveTo(rx,ryp);ctx.lineTo(rx-4,ryp+14);ctx.stroke();}
}else if(CFG.weather==='snow'){
  for(const p of parts){const sx=(p.x*W+Math.sin(t*p.s+p.p)*24+W)%W,sy=(p.y*H+t*42*p.s)%H;ctx.fillStyle='rgba(230,244,255,.82)';ctx.beginPath();ctx.arc(sx,sy,p.r,0,6.283);ctx.fill();}
}else if(CFG.star_alpha>0.35){
  for(const f of parts.slice(0,40)){
    const x=(f.x*W+Math.sin(t*f.s+f.p)*26-mx*W*.09),y=(.60+f.y*.38)*H+Math.cos(t*f.s*1.3+f.p)*14;
    const a=.3+.7*Math.abs(Math.sin(t*f.s*2+f.p));
    ctx.fillStyle='rgba(190,255,140,'+a+')';ctx.shadowColor='rgba(190,255,140,.9)';ctx.shadowBlur=10;ctx.beginPath();ctx.arc(x,y,f.r,0,6.283);ctx.fill();
  }
  ctx.shadowBlur=0;
}
for(let i=bursts.length-1;i>=0;i--){
  const b=bursts[i];b.x+=b.vx;b.y+=b.vy;b.vx*=.97;b.vy*=.97;b.rot+=b.vr;b.life-=.018;
  if(b.life<=0){bursts.splice(i,1);continue;}
  ctx.save();ctx.translate(b.x,b.y);ctx.rotate(b.rot);ctx.globalAlpha=b.life;ctx.fillStyle=b.c;
  if(b.shape===0){ctx.beginPath();ctx.moveTo(0,-b.s);ctx.lineTo(b.s,b.s);ctx.lineTo(-b.s,b.s);ctx.closePath();ctx.fill();}
  else if(b.shape===1){ctx.fillRect(-b.s*.7,-b.s*.7,b.s*1.4,b.s*1.4);}
  else{ctx.beginPath();ctx.arc(0,0,b.s*.65,0,6.283);ctx.fill();}
  ctx.restore();
}
requestAnimationFrame(frame);}
requestAnimationFrame(frame);
})();
</script></body></html>"""


def get_sky_palette(hour):
    if 5 <= hour < 8:
        return ("#100A1C", "#2B1B36", "#5C2E40", 0.35, "#FFE0B2", "rgba(255,180,120,.65)", False, (hour - 5) / 13.0)
    if 8 <= hour < 16:
        return ("#0B1E38", "#163B63", "#2A5A7E", 0.0, "#FFF9D6", "rgba(255,245,190,.72)", False, (hour - 5) / 13.0)
    if 16 <= hour <= 19:
        return ("#070914", "#1B1730", "#3B2034", 0.65, "#FFD166", "rgba(245,158,11,.7)", True, min(0.95, (hour - 5) / 14.0))
    night_pos = ((hour - 19) % 24) / 10.0
    return ("#03060E", "#0B1324", "#162036", 1.0, "#FFF4D6", "rgba(255,244,214,.55)", False, min(0.9, max(0.1, night_pos)))


def render_scene(title, subtitle, accent="#F59E0B", chips=None, icon="🏔️", eyebrow="Mussoorie · Queen of the Hills", height=320):
    hour = st.session_state.sky_hour
    sky_top, sky_mid, sky_bot, star_a, orb_core, orb_glow, wl, orb_pos = get_sky_palette(hour)
    w_map = {"✨ Clear": "clear", "🌧️ Monsoon": "rain", "❄️ Snow": "snow"}
    cfg = {
        "accent": accent,
        "sky_top": sky_top,
        "sky_mid": sky_mid,
        "sky_bot": sky_bot,
        "star_alpha": star_a,
        "orb_core": orb_core,
        "orb_glow": orb_glow,
        "winterline": wl,
        "orb_pos": orb_pos,
        "weather": w_map.get(st.session_state.weather_mode, "clear"),
    }
    clock_str = f"{hour:02d}:00" + (" · Winterline!" if wl else "")
    chips_html = "".join(f"<span class='c'>{html_lib.escape(c)}</span>" for c in (chips or []))
    page = (
        SCENE_HTML.replace("__ACCENT__", accent)
        .replace("__CFG__", json.dumps(cfg))
        .replace("__CLOCK__", clock_str)
        .replace("__ICON__", icon)
        .replace("__TITLE__", html_lib.escape(title))
        .replace("__SUB__", html_lib.escape(subtitle))
        .replace("__EYEBROW__", html_lib.escape(eyebrow))
        .replace("__CHIPS__", chips_html)
    )
    render_html(page, height=height)


def set_theme_vars(accent, bg="#06080F"):
    st.markdown(
        f"<div class='accent-set'></div><style>:root{{--accent:{accent}; --bg:{bg};}}</style>",
        unsafe_allow_html=True,
    )

# =====================================================
# PLAYABLE 3D TOPOGRAPHIC RIDGE MAP (MOUSE + TOUCH ORBIT + TAP-TO-PIN)
# =====================================================
RIDGE_3D_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>*{margin:0;padding:0;box-sizing:border-box}html,body{width:100%;height:100%;overflow:hidden;background:transparent;font-family:Inter,'Segoe UI',sans-serif}
.wrap{position:absolute;inset:0;border-radius:24px;overflow:hidden;border:1px solid #2A3646;background:radial-gradient(ellipse at 50% 0%,#142234 0%,#060B12 78%);cursor:grab;touch-action:none}
.wrap:active{cursor:grabbing}
canvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
.badge{position:absolute;top:12px;left:14px;right:14px;max-width:max-content;background:rgba(8,14,22,.8);border:1px solid rgba(255,255,255,.15);color:#CBD5E1;font-size:.66rem;font-weight:700;letter-spacing:.07em;padding:5px 11px;border-radius:999px;pointer-events:none}
</style></head><body>
<div class="wrap"><canvas id="c"></canvas><div class="badge">🪐 DRAG / SWIPE TO ORBIT 3D RIDGE · TAP PEAK TO PIN</div></div>
<script>
(function(){
const D=__DATA__;
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
let W=0,H=0,rotY=0.55,rotX=0.52,dragging=false,lx=0,ly=0,mx=-1,my=-1,pinned=null,autoSpin=true,touchDist=0;
function rs(){const d=Math.min(window.devicePixelRatio||1,2);W=innerWidth;H=innerHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);}
rs();addEventListener('resize',rs);

const hc={};D.hubs.forEach(function(h){hc[h.n]=h.c;});
const topIdx={};D.top.forEach(function(n,i){topIdx[n]=i+1;});
function elev(x,z){return Math.sin(x*1.1)*Math.cos(z*1.1)*0.65+Math.sin((x+z)*0.7)*0.45+0.35;}
function proj(x,y,z){
  const cy=Math.cos(rotY),sy=Math.sin(rotY),cx=Math.cos(rotX),sx=Math.sin(rotX);
  const x1=x*cy-z*sy,z1=x*sy+z*cy;
  const y2=y*cx-z1*sx,z2=y*sx+z1*cx+7.8;
  const sc=Math.min(W,H)*0.94/Math.max(1.5,z2);
  return {x:W/2+x1*sc,y:H*0.54-y2*sc,z:z2,sc:sc};
}
function hs(s){let a=0;for(let i=0;i<s.length;i++)a=(a*31+s.charCodeAt(i))|0;return((a>>>0)%1000)/1000-.5;}
D.spots.forEach(function(s){
  s.wx=((s.s-5.5)/4.8)*2.7+hs(s.n)*0.22;
  s.wz=((s.t-5.5)/4.8)*2.7+hs(s.n+'~')*0.22;
  s.wy=elev(s.wx,s.wz)+0.15+(s.m/100)*0.85;
});
function tryPin(px,py){
  let best=null,bd=26;
  D.spots.forEach(function(s){const p=proj(s.wx,s.wy,s.wz);const d=Math.hypot(px-p.x,py-p.y);if(d<bd){bd=d;best=s;}});
  pinned=(best&&pinned&&pinned.n===best.n)?null:best;
}

/* Mouse Controls */
cv.addEventListener('mousedown',function(e){dragging=true;autoSpin=false;lx=e.clientX;ly=e.clientY;});
addEventListener('mouseup',function(){dragging=false;});
addEventListener('mousemove',function(e){
  const r=cv.getBoundingClientRect();mx=e.clientX-r.left;my=e.clientY-r.top;
  if(dragging){rotY+=(e.clientX-lx)*0.008;rotX=Math.max(0.22,Math.min(1.15,rotX+(e.clientY-ly)*0.006));lx=e.clientX;ly=e.clientY;}
});
cv.addEventListener('mouseleave',function(){mx=-1;my=-1;});
cv.addEventListener('click',function(e){const r=cv.getBoundingClientRect();tryPin(e.clientX-r.left,e.clientY-r.top);});

/* Touch Controls for Mobile */
cv.addEventListener('touchstart',function(e){
  if(e.touches.length===1){
    dragging=true;autoSpin=false;touchDist=0;
    lx=e.touches[0].clientX;ly=e.touches[0].clientY;
  }
},{passive:false});
cv.addEventListener('touchmove',function(e){
  if(dragging&&e.touches.length===1){
    e.preventDefault();
    const cx=e.touches[0].clientX,cy=e.touches[0].clientY;
    const dx=cx-lx,dy=cy-ly;
    touchDist+=Math.hypot(dx,dy);
    rotY+=dx*0.01;rotX=Math.max(0.22,Math.min(1.15,rotX+dy*0.008));
    lx=cx;ly=cy;
  }
},{passive:false});
cv.addEventListener('touchend',function(e){
  dragging=false;
  if(touchDist<10&&e.changedTouches.length){
    const r=cv.getBoundingClientRect();
    tryPin(e.changedTouches[0].clientX-r.left,e.changedTouches[0].clientY-r.top);
  }
});

function box(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}

function frame(ts){
  const t=ts*.001;
  if(autoSpin)rotY+=0.0022;
  ctx.clearRect(0,0,W,H);
  const N=16,span=3.0;
  ctx.lineWidth=1;
  for(let i=0;i<=N;i++){
    const u=-span+(i/N)*span*2;
    ctx.strokeStyle='rgba(56,189,248,0.14)';ctx.beginPath();
    for(let j=0;j<=N;j++){const v=-span+(j/N)*span*2;const p=proj(u,elev(u,v),v);j?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y);}
    ctx.stroke();
    ctx.strokeStyle='rgba(167,139,250,0.12)';ctx.beginPath();
    for(let j=0;j<=N;j++){const v=-span+(j/N)*span*2;const p=proj(v,elev(v,u),u);j?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y);}
    ctx.stroke();
  }
  const ux=((D.user.s-5.5)/4.8)*2.7,uz=((D.user.t-5.5)/4.8)*2.7,uy=elev(ux,uz)+0.2;
  const up=proj(ux,uy,uz),upTop=proj(ux,uy+1.4,uz);
  const ug=ctx.createLinearGradient(up.x,up.y,upTop.x,upTop.y);ug.addColorStop(0,'rgba(0,245,212,.9)');ug.addColorStop(1,'rgba(0,245,212,0)');
  ctx.strokeStyle=ug;ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(up.x,up.y);ctx.lineTo(upTop.x,upTop.y);ctx.stroke();
  ctx.fillStyle='#00F5D4';ctx.beginPath();ctx.arc(up.x,up.y,6,0,6.283);ctx.fill();
  ctx.font='800 11px Inter,sans-serif';ctx.textAlign='center';ctx.fillText('YOU',upTop.x,upTop.y-6);

  const projected=D.spots.map(function(s){return {s:s,p:proj(s.wx,s.wy,s.wz),base:proj(s.wx,elev(s.wx,s.wz),s.wz)};}).sort(function(a,b){return b.p.z-a.p.z;});
  let hover=null,hd=20;
  projected.forEach(function(item){
    const s=item.s,p=item.p,b=item.base,col=hc[s.h]||'#F59E0B';
    const isTop=!!topIdx[s.n];
    ctx.strokeStyle=isTop?col:'rgba(255,255,255,0.22)';ctx.lineWidth=isTop?2.2:1;
    ctx.beginPath();ctx.moveTo(b.x,b.y);ctx.lineTo(p.x,p.y);ctx.stroke();
    if(isTop){
      const sky=proj(s.wx,s.wy+1.8+Math.sin(t*3+topIdx[s.n])*0.12,s.wz);
      const lg=ctx.createLinearGradient(p.x,p.y,sky.x,sky.y);lg.addColorStop(0,col);lg.addColorStop(1,'rgba(255,255,255,0)');
      ctx.strokeStyle=lg;ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(sky.x,sky.y);ctx.stroke();
      ctx.save();ctx.setLineDash([5,6]);ctx.lineDashOffset=-t*20;ctx.strokeStyle='rgba(0,245,212,.55)';ctx.lineWidth=1.3;
      ctx.beginPath();ctx.moveTo(up.x,up.y);ctx.lineTo(p.x,p.y);ctx.stroke();ctx.restore();
    }
    const r=(isTop?6.5:3.8)+(s.m/100)*2.5;
    ctx.fillStyle=col;ctx.beginPath();ctx.arc(p.x,p.y,r,0,6.283);ctx.fill();
    ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(p.x,p.y,r*0.45,0,6.283);ctx.fill();
    if(isTop){
      ctx.fillStyle='#fff';ctx.font='800 11px Inter,sans-serif';ctx.textAlign='left';
      ctx.shadowColor='#000';ctx.shadowBlur=6;ctx.fillText(topIdx[s.n]+'. '+s.n,p.x+r+6,p.y+4);ctx.shadowBlur=0;
    }
    if(mx>=0){const d=Math.hypot(mx-p.x,my-p.y);if(d<hd){hd=d;hover=item;}}
  });
  /* Auto-wrapping Hub Legend for narrow mobile viewports */
  let lx=16,lyp=H-14;ctx.font='600 10.5px Inter,sans-serif';ctx.textAlign='left';
  D.hubs.forEach(function(h){
    const tw=ctx.measureText(h.n).width+28;
    if(lx+tw>W-12){lx=16;lyp-=18;}
    ctx.fillStyle=h.c;ctx.beginPath();ctx.arc(lx+5,lyp-4,4.5,0,6.283);ctx.fill();
    ctx.fillStyle='#CBD5E1';ctx.fillText(h.n,lx+14,lyp);
    lx+=tw;
  });
  const active=hover||(pinned?{s:pinned,p:proj(pinned.wx,pinned.wy,pinned.wz)}:null);
  if(active){
    const s=active.s,p=active.p;
    const lines=[s.n+(pinned&&pinned.n===s.n?' 📌':''),s.h+' · ⭐ '+s.r,'Match '+s.m.toFixed(1)+'%','Thrill '+s.t+'  Seclusion '+s.s+'  Drive '+s.d+'  Crowd '+s.c];
    let w=0;lines.forEach(function(l,i){ctx.font=(i===0?'800 13px':'600 11.5px')+' Inter,sans-serif';w=Math.max(w,ctx.measureText(l).width);});w+=24;const h=lines.length*19+14;
    let bx=Math.max(8,Math.min(W-w-8,p.x+14)),by=p.y-h-8;if(by<42)by=Math.min(H-h-36,p.y+14);
    ctx.fillStyle='rgba(9,14,22,.95)';ctx.strokeStyle=hc[s.h]||'#F59E0B';ctx.lineWidth=1.5;box(bx,by,w,h,12);ctx.fill();ctx.stroke();
    ctx.textAlign='left';lines.forEach(function(l,i){ctx.fillStyle=i===0?'#fff':(i===2?'#34D399':'#CBD5E1');ctx.font=(i===0?'800 13px':'600 11.5px')+' Inter,sans-serif';ctx.fillText(l,bx+12,by+20+i*19);});
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
})();
</script></body></html>"""


def render_3d_ridge(scored_df, user_prefs, top_names, height=520):
    spots = [
        {
            "n": str(r["Name"]),
            "h": str(r["Optimized Hub"]),
            "s": float(r["Seclusion"]),
            "t": float(r["Thrill"]),
            "d": float(r["Driving Diff."]),
            "c": float(r["Crowd Density"]),
            "r": float(r["Initial Rating"]),
            "m": float(r["match_score"]),
        }
        for _, r in scored_df.iterrows()
    ]
    payload = {
        "spots": spots,
        "user": {"s": float(user_prefs["Seclusion"]), "t": float(user_prefs["Thrill"])},
        "top": [str(n) for n in top_names],
        "hubs": [{"n": h, "c": c} for h, c in HUB_COLORS.items()],
    }
    render_html(RIDGE_3D_HTML.replace("__DATA__", json.dumps(payload).replace("</", "<\\/")), height=height)

# =====================================================
# DOWNLOADABLE 1920s CUBIST / ART DECO TRAVEL POSTER (MY TRIP)
# =====================================================
POSTER_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@800&family=Inter:wght@600;800&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:transparent;display:flex;flex-direction:column;align-items:center;gap:12px;font-family:Inter,sans-serif;padding:6px}
canvas{border-radius:16px;box-shadow:0 20px 48px rgba(0,0,0,.55);width:100%;max-width:480px;height:auto;border:1px solid rgba(255,255,255,.15)}
button{background:linear-gradient(135deg,#F59E0B,#FB7185);color:#140B02;border:none;border-radius:999px;padding:10px 22px;font-weight:800;font-size:.84rem;cursor:pointer;box-shadow:0 10px 24px rgba(245,158,11,.35);transition:transform .18s ease}
button:hover{transform:translateY(-2px)}
</style></head><body>
<canvas id="p" width="540" height="720"></canvas>
<button id="dl">⬇️ Download Vintage Travel Poster (PNG)</button>
<script>
(function(){
const D=__DATA__;
const cv=document.getElementById('p'),ctx=cv.getContext('2d'),W=540,H=720;
function draw(){
  ctx.fillStyle='#F3E7CE';ctx.fillRect(0,0,W,H);
  const pad=24,ix=pad,iy=pad,iw=W-pad*2,ih=H-pad*2;
  const g=ctx.createLinearGradient(0,iy,0,iy+ih);
  g.addColorStop(0,'#0E172A');g.addColorStop(.42,'#3B1F3A');g.addColorStop(.62,'#D95D39');g.addColorStop(.78,'#F59E0B');g.addColorStop(1,'#101A26');
  ctx.fillStyle=g;ctx.fillRect(ix,iy,iw,ih);
  const sx=W/2,sy=245;
  for(let i=0;i<16;i++){
    const a=(Math.PI*2/16)*i;ctx.strokeStyle='rgba(255,232,163,0.16)';ctx.lineWidth=3;
    ctx.beginPath();ctx.moveTo(sx,sy);ctx.lineTo(sx+Math.cos(a)*260,sy+Math.sin(a)*260);ctx.stroke();
  }
  ctx.fillStyle='#FFE8A3';ctx.beginPath();ctx.arc(sx,sy,66,0,6.283);ctx.fill();
  ctx.strokeStyle='#F3E7CE';ctx.lineWidth=2;ctx.setLineDash([6,6]);ctx.beginPath();ctx.arc(sx,sy,84,0,6.283);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#1C2B42';ctx.beginPath();ctx.moveTo(ix,440);ctx.lineTo(150,270);ctx.lineTo(295,380);ctx.lineTo(420,255);ctx.lineTo(ix+iw,410);ctx.lineTo(ix+iw,iy+ih);ctx.lineTo(ix,iy+ih);ctx.closePath();ctx.fill();
  ctx.fillStyle='#101B2B';ctx.beginPath();ctx.moveTo(ix,470);ctx.lineTo(220,320);ctx.lineTo(360,425);ctx.lineTo(ix+iw,340);ctx.lineTo(ix+iw,iy+ih);ctx.lineTo(ix,iy+ih);ctx.closePath();ctx.fill();
  ctx.fillStyle='#F3E7CE';ctx.textAlign='center';
  ctx.font='800 13px Inter,sans-serif';ctx.fillText('GARHWAL HIMALAYA · ELEV. 2,005 M',W/2,64);
  ctx.font='800 46px Syne,Inter,sans-serif';ctx.fillText('MUSSOORIE',W/2,118);
  ctx.font='700 12px Inter,sans-serif';ctx.fillStyle='#FDE68A';ctx.fillText('THE QUEEN OF THE HILLS · CUSTOM EXPEDITION',W/2,142);
  ctx.fillStyle='rgba(10,16,26,0.84)';ctx.fillRect(48,430,W-96,216);
  ctx.strokeStyle='#F59E0B';ctx.lineWidth=2;ctx.strokeRect(48,430,W-96,216);
  ctx.fillStyle='#F59E0B';ctx.font='800 12px Inter,sans-serif';ctx.fillText('OFFICIAL ROUTE MANIFEST · '+D.hubs+' HUBS · ⭐ '+D.avg,W/2,456);
  ctx.textAlign='left';ctx.fillStyle='#F8FAFC';ctx.font='700 14px Inter,sans-serif';
  D.stops.slice(0,6).forEach(function(st,idx){
    ctx.fillStyle='#00F5D4';ctx.fillText('0'+(idx+1),68,486+idx*26);
    ctx.fillStyle='#F8FAFC';ctx.fillText(st.slice(0,34),102,486+idx*26);
  });
  if(D.stops.length>6){ctx.fillStyle='#94A3B8';ctx.font='600 12px Inter,sans-serif';ctx.fillText('+ '+(D.stops.length-6)+' more stops in CSV...',102,638);}
  ctx.textAlign='center';ctx.fillStyle='#CBD5E1';ctx.font='700 11px Inter,sans-serif';ctx.fillText('GENERATED BY MUSSOORIE VIBE ENGINE',W/2,676);
}
document.fonts.ready.then(draw);
draw();
document.getElementById('dl').onclick=function(){
  const a=document.createElement('a');a.download='mussoorie_vintage_poster.png';a.href=cv.toDataURL('image/png');a.click();
};
})();
</script></body></html>"""


def render_poster(trip_df):
    payload = {
        "stops": [f"{r['Name']} ({r['Optimized Hub']})" for _, r in trip_df.iterrows()],
        "hubs": int(trip_df["Optimized Hub"].nunique()),
        "avg": f"{trip_df['Initial Rating'].mean():.2f}",
    }
    render_html(POSTER_HTML.replace("__DATA__", json.dumps(payload).replace("</", "<\\/")), height=740)

# =====================================================
# ALPINE CABLE-CAR SKYLINE TRAIL (CANVAS)
# =====================================================
TRAIL_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>*{margin:0;padding:0;box-sizing:border-box}html,body{width:100%;height:100%;overflow:hidden;background:transparent;font-family:Inter,'Segoe UI',sans-serif}
.wrap{position:absolute;inset:0;border-radius:22px;overflow:hidden;border:1px solid #2A3644;background:linear-gradient(180deg,#0E1824,#080D14)}
canvas{position:absolute;inset:0;width:100%;height:100%}</style></head><body><div class="wrap"><canvas id="c"></canvas></div>
<script>
(function(){
const S=__DATA__;const cv=document.getElementById('c'),ctx=cv.getContext('2d');let W=0,H=0,pts=[],nodes=[];
function cr(p0,p1,p2,p3,t){const t2=t*t,t3=t2*t;return{x:.5*((2*p1.x)+(-p0.x+p2.x)*t+(2*p0.x-5*p1.x+4*p2.x-p3.x)*t2+(-p0.x+3*p1.x-3*p2.x+p3.x)*t3),y:.5*((2*p1.y)+(-p0.y+p2.y)*t+(2*p0.y-5*p1.y+4*p2.y-p3.y)*t2+(-p0.y+3*p1.y-3*p2.y+p3.y)*t3)};}
function build(){const d=Math.min(window.devicePixelRatio||1,2);W=innerWidth;H=innerHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);
const n=S.length,pl=Math.min(64,W*.12),pr=pl;nodes=S.map(function(s,i){return{x:n===1?W/2:pl+i*(W-pl-pr)/(n-1),y:H*.54+Math.sin(i*1.35)*H*.18,s:s};});
pts=[];if(n===1){pts=[nodes[0],nodes[0]];return;}
for(let i=0;i<n-1;i++){const p0=nodes[Math.max(i-1,0)],p1=nodes[i],p2=nodes[i+1],p3=nodes[Math.min(i+2,n-1)];for(let k=0;k<40;k++)pts.push(cr(p0,p1,p2,p3,k/40));}pts.push(nodes[n-1]);}
build();addEventListener('resize',build);
function fit(txt,mw){ctx.font='700 11px Inter,sans-serif';if(ctx.measureText(txt).width<=mw)return txt;while(txt.length>3&&ctx.measureText(txt+'…').width>mw)txt=txt.slice(0,-1);return txt+'…';}
function frame(ts){const t=ts*.001;ctx.clearRect(0,0,W,H);
for(let i=0;i<36;i++){ctx.fillStyle='rgba(255,255,255,'+(.15+.25*Math.abs(Math.sin(t+i)))+')';ctx.fillRect((i*97)%W,(i*53)%(H*.48),1.6,1.6);}
if(pts.length>1){
  ctx.beginPath();ctx.moveTo(0,H);ctx.lineTo(pts[0].x,pts[0].y+12);
  pts.forEach(function(p){ctx.lineTo(p.x,p.y+12);});
  ctx.lineTo(W,H);ctx.closePath();
  const mg=ctx.createLinearGradient(0,H*.3,0,H);mg.addColorStop(0,'rgba(45,212,191,.18)');mg.addColorStop(1,'rgba(8,13,20,.95)');
  ctx.fillStyle=mg;ctx.fill();
  ctx.lineWidth=10;ctx.strokeStyle='rgba(45,212,191,.12)';ctx.beginPath();pts.forEach(function(p,i){i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y);});ctx.stroke();
  ctx.save();ctx.setLineDash([8,9]);ctx.lineDashOffset=-t*24;ctx.lineWidth=3;ctx.strokeStyle='#2DD4BF';ctx.beginPath();pts.forEach(function(p,i){i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y);});ctx.stroke();ctx.restore();
}
const sp=(W/Math.max(nodes.length-1,1));
nodes.forEach(function(n,i){const pulse=1+.12*Math.sin(t*2+i);const g=ctx.createRadialGradient(n.x,n.y,0,n.x,n.y,32);g.addColorStop(0,n.s.c+'99');g.addColorStop(1,n.s.c+'00');ctx.fillStyle=g;ctx.beginPath();ctx.arc(n.x,n.y,32,0,6.283);ctx.fill();
ctx.fillStyle='#0D141C';ctx.strokeStyle=n.s.c;ctx.lineWidth=3;ctx.beginPath();ctx.arc(n.x,n.y,15*pulse,0,6.283);ctx.fill();ctx.stroke();
ctx.fillStyle='#fff';ctx.font='800 13px Inter,sans-serif';ctx.textAlign='center';ctx.fillText(i+1,n.x,n.y+5);
const lab=fit(n.s.n,Math.max(sp*1.5,78));ctx.fillStyle='#E2E8F0';ctx.font='700 11px Inter,sans-serif';ctx.fillText(lab,Math.max(46,Math.min(W-46,n.x)),i%2?n.y+42:n.y-28);});
if(pts.length>1){const k=Math.floor((t*18)%pts.length),p=pts[k];ctx.font='22px serif';ctx.textAlign='center';ctx.fillText('🚠',p.x,p.y-14);}
requestAnimationFrame(frame);}
requestAnimationFrame(frame);
})();
</script></body></html>"""


def render_trail(stops, height=250):
    data = json.dumps([{"n": n, "c": c} for n, c in stops]).replace("</", "<\\/")
    render_html(TRAIL_HTML.replace("__DATA__", data), height=height)

# =====================================================
# GENERATIVE CUBIST ART + SURREALIST TAROT PERSONA
# =====================================================
def make_cubist_svg(name, hub, thrill, seclusion):
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    c1 = HUB_COLORS.get(hub, "#38BDF8")
    c2 = ["#FF6B6B", "#FFD166", "#00F5D4", "#A78BFA", "#F472B6"][h % 5]
    sun_x = 40 + (h % 220)
    sun_y = 22 + (h % 28)
    p1 = 76 - int(thrill) * 4
    p2 = 86 - int(seclusion) * 4
    return (
        f"<svg viewBox='0 0 320 118' width='100%' height='118' preserveAspectRatio='xMidYMid slice' xmlns='http://www.w3.org/2000/svg'>"
        f"<defs><linearGradient id='g{h}' x1='0' y1='0' x2='1' y2='1'>"
        f"<stop offset='0%' stop-color='{c1}' stop-opacity='0.36'/>"
        f"<stop offset='100%' stop-color='#0B111A' stop-opacity='0.96'/></linearGradient></defs>"
        f"<rect width='320' height='118' fill='url(#g{h})'/>"
        f"<circle cx='{sun_x}' cy='{sun_y}' r='19' fill='{c2}' fill-opacity='0.84'/>"
        f"<circle cx='{sun_x}' cy='{sun_y}' r='30' fill='none' stroke='{c2}' stroke-opacity='0.36' stroke-dasharray='4 4'/>"
        f"<polygon points='-10,118 75,{p1} 170,118' fill='{c1}' fill-opacity='0.44'/>"
        f"<polygon points='75,{p1} 135,118 170,118' fill='#080E16' fill-opacity='0.46'/>"
        f"<polygon points='110,118 225,{p2} 330,118' fill='{c2}' fill-opacity='0.34'/>"
        f"<polygon points='225,{p2} 275,118 330,118' fill='#080E16' fill-opacity='0.52'/>"
        f"<line x1='0' y1='100' x2='320' y2='100' stroke='rgba(255,255,255,0.14)' stroke-width='1'/>"
        f"</svg>"
    )


def get_vibe_archetype(u_t, u_s, u_d, u_c):
    if u_t >= 7 and u_s >= 7:
        return (
            "XI · The Phantom of Lambi Dehar",
            "You chase eerie fog, wild ridgelines, and forgotten mountain trails far from the crowd.",
            "“Where the pines grow quiet and the mist turns silver, your story begins.”",
            "#A78BFA",
        )
    if u_s >= 7 and u_t <= 6:
        return (
            "VII · The Cloudwalker of Landour",
            "Silent cedar canopies, slow sunset horizons, and hidden benches with zero tourist noise.",
            "“A warm cup, a silent deodar trail, and the whole Doon Valley below.”",
            "#00F5D4",
        )
    if u_t >= 7 and u_s < 7:
        return (
            "XIX · The Ridge Alchemist",
            "Steep climbs, dramatic cliff views, and high-energy mountain stops keep your pulse up.",
            "“Every hairpin bend is a dare—and the summit always pays off.”",
            "#FF6B6B",
        )
    if u_d <= 4 and u_c >= 5:
        return (
            "IV · The Colonial Café Flâneur",
            "Smooth mountain roads, iconic heritage strolls, warm pancakes, and lively bazaar buzz.",
            "“History tastes best with ginger tea and a window seat on the ridge.”",
            "#F59E0B",
        )
    return (
        "0 · The Winterline Wanderer",
        "A balanced blend of scenic viewpoints, charming stops, and just enough adventure on the ridge.",
        "“Follow the crimson horizon—the hills have a secret waiting for you.”",
        "#38BDF8",
    )


def render_archetype_banner(u_t, u_s, u_d, u_c):
    title, desc, prophecy, col = get_vibe_archetype(u_t, u_s, u_d, u_c)
    svg = (
        f"<svg class='arch-svg' viewBox='0 0 80 80' xmlns='http://www.w3.org/2000/svg'>"
        f"<circle cx='40' cy='40' r='35' fill='none' stroke='{col}' stroke-width='1.8' stroke-dasharray='6 5'/>"
        f"<polygon points='40,8 68,58 12,58' fill='{col}' fill-opacity='0.22' stroke='{col}' stroke-width='2'/>"
        f"<polygon points='40,72 64,26 16,26' fill='none' stroke='#00F5D4' stroke-opacity='0.45' stroke-width='1.2'/>"
        f"<circle cx='40' cy='40' r='9' fill='#F8FAFC'/>"
        f"<circle cx='43' cy='38' r='3.5' fill='#0B111A'/>"
        f"</svg>"
    )
    st.markdown(
        f"<div class='archetype'>{svg}<div>"
        f"<div class='arch-kicker'>🔮 Your Live Mountain Tarot Card</div>"
        f"<div class='arch-title'>{title}</div>"
        f"<div class='arch-desc'>{desc}</div>"
        f"<div class='arch-prophecy'>{prophecy}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

# =====================================================
# HTML RENDERERS
# =====================================================
def render_section(title, note=None):
    st.markdown(f"<div class='sec'><h3>{title}</h3></div>", unsafe_allow_html=True)
    if note:
        st.markdown(f"<div class='sec-note'>{note}</div>", unsafe_allow_html=True)


def build_tags_html(tag_string):
    tags = [t.strip() for t in str(tag_string).split(",") if t.strip()]
    pills = "".join(f"<span class='tag-pill'>#{html_lib.escape(t)}</span>" for t in tags[:5])
    return f"<div class='tag-container'>{pills}</div>"


def build_mini_bars_html(row):
    specs = [
        ("⚡ Thrill", row["Thrill"], "#FF6B6B"),
        ("🌲 Seclusion", row["Seclusion"], "#00F5D4"),
        ("🚗 Drive Diff", row["Driving Diff."], "#FFD166"),
        ("👥 Crowd", row["Crowd Density"], "#A78BFA"),
    ]
    parts = []
    for label, val, color in specs:
        pct = int(val) * 10
        parts.append(
            f"<div class='bar-row'>"
            f"<span class='bar-label'>{label}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct}%; background:{color}; color:{color};'></div></div>"
            f"<span style='width:24px; text-align:right; font-weight:700;'>{val}</span>"
            f"</div>"
        )
    return "".join(parts)


def render_trading_card(row, rank, delay=0.0):
    medals = ["🥇", "🥈", "🥉"]
    medal = medals[rank] if rank < len(medals) else f"#{rank + 1}"
    pct = max(0.0, min(100.0, float(row["match_score"])))
    st.markdown(
        f"<div class='tcard' style='animation-delay:0s,{delay:.2f}s;'><div class='tcard-in'>"
        f"<div class='tc-top'><span class='tc-medal'>{medal}</span>"
        f"<div class='mring' style='--p:{pct:.1f};'><span>{pct:.0f}%</span></div></div>"
        f"<span class='hub-badge'>📍 {html_lib.escape(str(row['Optimized Hub']))}</span> <span class='rating-badge'>⭐ {row['Initial Rating']}</span>"
        f"<p class='tc-name'>{html_lib.escape(str(row['Name']))}</p>"
        f"{build_tags_html(row['Expert Tags'])}"
        f"{build_mini_bars_html(row)}"
        f"<div class='caution-box'>💡 <b>Pro Tip:</b> {html_lib.escape(str(row['Caution']))}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def render_flip_card(row, delay=0.0):
    art_svg = make_cubist_svg(str(row["Name"]), str(row["Optimized Hub"]), row["Thrill"], row["Seclusion"])
    st.markdown(
        f"<div class='flip' style='animation-delay:{delay:.2f}s;'><div class='flip-inner'>"
        f"<div class='flip-face flip-front'>"
        f"<div class='flip-art'>{art_svg}</div>"
        f"<div class='flip-body'>"
        f"<span class='hub-badge' style='align-self:flex-start;'>📍 {html_lib.escape(str(row['Optimized Hub']))}</span>"
        f"<p class='flip-name'>{html_lib.escape(str(row['Name']))}</p>"
        f"{build_tags_html(row['Expert Tags'])}"
        f"<div class='flip-rate-row'><span class='flip-rate'>⭐ {row['Initial Rating']}</span>"
        f"<span class='flip-hint'>↻ hover to flip</span></div>"
        f"</div></div>"
        f"<div class='flip-face flip-back'>"
        f"<span class='hub-badge' style='align-self:flex-start;'>📍 {html_lib.escape(str(row['Optimized Hub']))}</span>"
        f"<p class='flip-name' style='font-size:1.12rem;'>{html_lib.escape(str(row['Name']))}</p>"
        f"{build_mini_bars_html(row)}"
        f"<div class='caution-box'>💡 {html_lib.escape(str(row['Caution']))}</div>"
        f"</div></div></div>",
        unsafe_allow_html=True,
    )


def render_ticket(row, seat, delay=0.0):
    code = "".join(ch for ch in str(row["Optimized Hub"]).upper() if ch.isalpha())[:3] or "MSR"
    st.markdown(
        f"<div class='ticket' style='animation-delay:{delay:.2f}s;'>"
        f"<div class='tk-main'><span class='hub-badge'>📍 {html_lib.escape(str(row['Optimized Hub']))}</span> <span class='rating-badge'>⭐ {row['Initial Rating']}</span>"
        f"<p class='tk-name'>{html_lib.escape(str(row['Name']))}</p>"
        f"{build_tags_html(row['Expert Tags'])}"
        f"<div class='caution-box' style='margin-top:6px;'>💡 {html_lib.escape(str(row['Caution']))}</div></div>"
        f"<div class='tk-stub'><span class='tk-seat'>STOP</span><span class='tk-num'>{seat:02d}</span><span class='tk-code'>{code}</span></div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def create_radar_chart(row, user_prefs, height=240):
    categories = ["Thrill", "Seclusion", "Driving Diff.", "Crowd Density"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=[user_prefs[c] for c in categories] + [user_prefs[categories[0]]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Your Vibe",
            line=dict(color="#00F5D4", width=2.5),
            fillcolor="rgba(0, 245, 212, 0.22)",
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[row[c] for c in categories] + [row[categories[0]]],
            theta=categories + [categories[0]],
            fill="toself",
            name=row["Name"],
            line=dict(color="#FF6B6B", width=2.5),
            fillcolor="rgba(255, 107, 107, 0.25)",
            marker=dict(size=5),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(visible=True, range=[0, 10], gridcolor="rgba(255,255,255,0.12)", linecolor="rgba(255,255,255,0.12)", tickfont=dict(size=9)),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.12)", tickfont=dict(size=11)),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5, font=dict(size=10)),
        height=height,
        margin=dict(l=30, r=30, t=14, b=34),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
    )
    return fig


def create_compare_radar(rows_df, user_prefs, height=420):
    categories = ["Thrill", "Seclusion", "Driving Diff.", "Crowd Density"]
    palette = ["#FF6B6B", "#FFD166", "#A78BFA", "#38BDF8", "#F472B6"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=[user_prefs[c] for c in categories] + [user_prefs[categories[0]]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Your Vibe",
            line=dict(color="#00F5D4", width=3),
            fillcolor="rgba(0, 245, 212, 0.18)",
        )
    )
    for i, (_, r) in enumerate(rows_df.iterrows()):
        fig.add_trace(
            go.Scatterpolar(
                r=[r[c] for c in categories] + [r[categories[0]]],
                theta=categories + [categories[0]],
                name=r["Name"],
                line=dict(color=palette[i % len(palette)], width=2, dash="dot"),
                marker=dict(size=5),
            )
        )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(visible=True, range=[0, 10], gridcolor="rgba(255,255,255,0.12)", tickfont=dict(size=9)),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.12)", tickfont=dict(size=12)),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(size=11)),
        height=height,
        margin=dict(l=40, r=40, t=20, b=50),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
    )
    return fig


def render_leaderboard(df, n=8):
    rows = []
    for i, (_, r) in enumerate(df.head(n).iterrows()):
        rows.append(
            f"<div class='lb-row' style='animation-delay:{i * 0.07:.2f}s;'>"
            f"<span class='lb-rank'>{i + 1}</span>"
            f"<div><div class='lb-name'>{html_lib.escape(str(r['Name']))}</div><div class='lb-hub'>📍 {html_lib.escape(str(r['Optimized Hub']))}</div></div>"
            f"<div class='lb-bar'><div class='lb-fill' style='width:{r['match_score']:.1f}%;'></div></div>"
            f"<span class='lb-score'>{r['match_score']:.1f}%</span>"
            f"</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def toggle_itinerary(spot_name):
    if spot_name in st.session_state.itinerary:
        st.session_state.itinerary.remove(spot_name)
        st.toast(f"Removed {spot_name} from your trip", icon="🗑️")
    else:
        st.session_state.itinerary.append(spot_name)
        st.toast(f"Added {spot_name} to your trip", icon="✅")


def trip_button(row, key_prefix, labels=("➕ Add to Trip", "✅ Saved to Trip")):
    in_trip = row["Name"] in st.session_state.itinerary
    st.button(
        labels[1] if in_trip else labels[0],
        key=f"{key_prefix}_{row['Name']}",
        width="stretch",
        on_click=toggle_itinerary,
        args=(row["Name"],),
    )

# =====================================================
# SQLITE REVIEWS DB
# =====================================================
@st.cache_resource
def get_connection():
    conn = sqlite3.connect("reviews.db", check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            location TEXT,
            rating INTEGER,
            review TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return conn

conn = get_connection()

# =====================================================
# TOP DOCK NAVIGATION + 24-HOUR SKY DIAL + WEATHER
# =====================================================
NAV_OPTIONS = [
    "🏔️ Discover Mussoorie",
    "🎯 Smart Vibe Engine",
    "🗺️ Discovery Lab",
    "🎒 My Trip",
    "💬 Community Lounge",
]


def _nav_label(x):
    return f"{x} ({len(st.session_state.itinerary)})" if x == "🎒 My Trip" else x


try:
    dock = st.container(key="dock")
except TypeError:
    dock = st.container()

with dock:
    d_nav, d_time, d_w = st.columns([3.0, 1.05, 0.85], vertical_alignment="center")
    with d_nav:
        if hasattr(st, "segmented_control"):
            _sel = st.segmented_control(
                "Explore",
                NAV_OPTIONS,
                default=st.session_state.last_page,
                key="nav_page",
                format_func=_nav_label,
                label_visibility="collapsed",
            )
            page = _sel or st.session_state.last_page
        else:
            page = st.radio(
                "Explore",
                NAV_OPTIONS,
                key="nav_page",
                format_func=_nav_label,
                horizontal=True,
                label_visibility="collapsed",
            )
        st.session_state.last_page = page
    with d_time:
        st.session_state.sky_hour = st.slider(
            "🕒 Sky Time",
            5,
            23,
            st.session_state.sky_hour,
            format="%02d:00",
            label_visibility="collapsed",
        )
    with d_w:
        st.session_state.weather_mode = st.selectbox(
            "Weather",
            ["✨ Clear", "🌧️ Monsoon", "❄️ Snow"],
            index=["✨ Clear", "🌧️ Monsoon", "❄️ Snow"].index(st.session_state.weather_mode),
            label_visibility="collapsed",
        )

# Continuous Infinite Marquee Ticker
_ticker_items = "".join(
    f"<span class='tk-item'>{t}</span>"
    for t in [
        f"📍 <b>{len(locations_df)}</b> curated spots",
        "⛰️ <b>2,005 m</b> above sea level",
        "🏛️ Founded <b>1825</b>",
        "🌅 Winterline <b>Oct–Jan</b>",
        "📚 Home of <b>Ruskin Bond</b>",
        "🙏 Dalai Lama's first home in exile, <b>1959</b>",
        "🍺 India's first brewery, <b>1850</b>",
    ]
)
st.markdown(
    f"<div class='ticker'><div class='tk-track'>"
    f"<div class='tk-group'>{_ticker_items}</div>"
    f"<div class='tk-group' aria-hidden='true'>{_ticker_items}</div>"
    f"</div></div>",
    unsafe_allow_html=True,
)

_n_trip = len(st.session_state.itinerary)
if _n_trip:
    st.markdown(f"<div class='trip-fab'>🎒 {_n_trip} stop{'s' if _n_trip != 1 else ''} saved</div>", unsafe_allow_html=True)

# =====================================================
# PAGE 1: DISCOVER MUSSOORIE (SURREALIST TIME-MACHINE)
# =====================================================
if page == "🏔️ Discover Mussoorie":
    set_theme_vars("#F59E0B")
    render_scene(
        "The Queen of the Hills",
        "Slide the 24-hour sky dial, mix live mountain audio, tap the sky to paint prisms, and explore Mussoorie's chapters.",
        accent="#F59E0B",
        chips=["⛰️ 2,005 m", "🌅 Winterline 17:00–19:00", "🎵 Sound Mixer", "✨ Tap Sky to Paint"],
        icon="🏔️",
        eyebrow="Mussoorie · Playable Observatory",
        height=330,
    )

    STORY_CARDS = [
        {
            "emoji": "🌿",
            "big": "Origin",
            "eyebrow": "🌿 Origin · The Name & Geography",
            "title": "Named After a Wild Mountain Shrub",
            "body": "Long before colonial bungalows lined the ridge, these Garhwal slopes were blanketed by a native shrub called <b>Mansūr</b> (<i>Coriaria nepalensis</i>), which gave the town its name—and why locals still affectionately call it <i>Mansuri</i>.",
            "points": [
                "<b>Elevation:</b> Sits at an average altitude of 2,005 m (6,580 ft), overlooking the Doon Valley on one side and snow-clad Garhwal peaks on the other.",
                "<b>Natural Divide:</b> Acts as a dramatic ridge-line town—just a 10-minute walk can shift you from bustling bazaars to silent oak and deodar forests.",
                "<b>Twin-Town Identity:</b> Mussoorie and the higher cantonment of Landour share the same horseshoe ridge, creating two completely different moods.",
            ],
            "footer": "✨ <b>Best Season:</b> March–June for crisp escapes; October–January for crystal-clear Himalayan views and winter snow.",
            "accent": "#00F5D4",
        },
        {
            "emoji": "🏕️",
            "big": "1823",
            "eyebrow": "🏕️ 1823–1827 · The Founding",
            "title": "Captain Young's Ridge & The First House",
            "body": "Originally part of the Garhwal Kingdom, Mussoorie was popularized in the early 1820s by <b>Captain Frederick Young</b> (founder of the first Gurkha battalion) and revenue official <b>F.J. Shore</b>.",
            "points": [
                "<b>The Shooting Lodge (1823):</b> Young and Shore built a modest hunting lodge on Camel's Back Road—the earliest European foothold on the ridge.",
                "<b>Mullingar Mansion (1825):</b> Constructed by Captain Young near Landour, it became Mussoorie's first permanent residence and still stands steeped in local legend.",
                "<b>Landour Sanatorium (1827):</b> A British military convalescent depot opened on the upper ridge, sparking the growth of Landour Bazaar and Sisters Bazaar.",
            ],
            "footer": "📍 <b>Visit It Today:</b> You can still explore Mullingar Mansion and walk the historic Camel's Back Road loop.",
            "accent": "#FFD166",
        },
        {
            "emoji": "🌅",
            "big": "Winterline",
            "eyebrow": "🌅 Rare Sky Phenomenon · Oct–Jan",
            "title": "The Magical Winterline",
            "body": "Between late October and January, Mussoorie puts on one of nature's rarest optical illusions—the <b>Winterline</b>, a glowing false horizon painted in bands of crimson, amber, gold, and violet.",
            "points": [
                "<b>Only Two Places on Earth:</b> This phenomenon is reliably visible only in the Garhwal Himalayas (Mussoorie/Landour) and parts of the Swiss Alps.",
                "<b>The Science:</b> Cold winter air traps warm dust and moisture over the Doon Valley below, refracting the setting sun into a razor-sharp ribbon of color.",
                "<b>Prime Viewing Window:</b> Appears for roughly 20–30 minutes just after sunset, turning the entire southern valley into a luminous canvas.",
            ],
            "footer": "📸 <b>Best Vantage Points:</b> Lal Tibba, Camel's Back Road, and the west-facing bends near George Everest.",
            "accent": "#FF6B6B",
        },
        {
            "emoji": "🔭",
            "big": "1832",
            "eyebrow": "🔭 1832 · Science on the Ridge",
            "title": "Where Mount Everest Got Its Name",
            "body": "In 1832, <b>Sir George Everest</b>, Surveyor General of India, chose the windswept western spur of Hathipaon to build his home and laboratory at Park Estate.",
            "points": [
                "<b>Mapping the Subcontinent:</b> From here, Everest directed the Great Trigonometrical Survey of India, measuring the height of the world's tallest peaks.",
                "<b>Naming Peak XV:</b> Though Everest objected to naming the mountain after himself, his successor Andrew Waugh honored him by naming Peak XV 'Mount Everest' in 1865.",
                "<b>360° Panorama:</b> The estate commands sweeping views of the Aglar River valley to the north and the Doon Valley to the south.",
            ],
            "footer": "📍 <b>Visit It Today:</b> George Everest House (Hathipaon) is now a restored heritage museum with a short hilltop hike.",
            "accent": "#A78BFA",
        },
        {
            "emoji": "⛪",
            "big": "1836",
            "eyebrow": "⛪ 1836–1854 · Himalayan Firsts",
            "title": "Churches, Libraries & India's First Brewery",
            "body": "Unlike Shimla, Mussoorie was never an official summer capital—giving it a livelier, more bohemian energy that produced a string of Himalayan firsts.",
            "points": [
                "<b>Christ Church (1836):</b> Widely regarded as the oldest church in the Himalayan region, famed for its Gothic architecture and stained-glass windows.",
                "<b>India's First Beer Brewery (1850):</b> Established by John Mackinnon at The Old Brewery, laying the foundation for brewing in colonial India.",
                "<b>Iconic Boarding Schools:</b> Home to St. George's College (1853), Woodstock School (1854), and Wynberg-Allen—making it India's classic hill-school town.",
            ],
            "footer": "🏛️ <b>Heritage Walk:</b> Start at Mussoorie Library (1843) at Gandhi Chowk and stroll past Christ Church toward Mall Road.",
            "accent": "#38BDF8",
        },
        {
            "emoji": "🙏",
            "big": "1959",
            "eyebrow": "🙏 1959 · The Tibetan Chapter",
            "title": "The Dalai Lama's First Home in Exile",
            "body": "On <b>20 April 1959</b>, after crossing the Himalayas from Tibet, the <b>14th Dalai Lama</b> arrived in Mussoorie and spent his first year in India here before relocating to Dharamsala.",
            "points": [
                "<b>Birla House & Happy Valley:</b> The Dalai Lama resided at Birla House while thousands of Tibetan refugees settled along the quiet slopes of Happy Valley.",
                "<b>First Tibetan School (1960):</b> India's very first school for Tibetan children was established right here in Mussoorie.",
                "<b>Living Culture:</b> Prayer flags, spinning wheels, authentic thukpa and momos, and the golden-roofed Shedup Choephelling Temple keep this heritage alive.",
            ],
            "footer": "🧘 <b>Don't Miss:</b> Climb the short trail to Dalai Hill at sunset for fluttering prayer flags and peaceful valley views.",
            "accent": "#F472B6",
        },
        {
            "emoji": "📚",
            "big": "Legends",
            "eyebrow": "📚 Ghosts & Literature",
            "title": "Ruskin Bond's Haven & Haunted Legends",
            "body": "Misty deodar forests and 19th-century stone estates have made Mussoorie a magnet for both beloved storytellers and spine-tingling folklore.",
            "points": [
                "<b>Literary Capital:</b> Celebrated author <b>Ruskin Bond</b> has lived in Landour since 1963, immortalizing its trails, tea shops, and monsoon rains in dozens of books.",
                "<b>The Savoy Mystery:</b> The iconic Savoy Hotel inspired Agatha Christie's debut novel <i>The Mysterious Affair at Styles</i> following a real 1911 poisoning case.",
                "<b>Eerie Ruins:</b> Abandoned limestone tunnels at Lambi Dehar Mines and lightning-prone Pari Tibba (Fairy Hill) are favorites for thrill-seekers.",
            ],
            "footer": "👻 <b>Vibe Tip:</b> Try the 'Haunted & Spooky' preset in the Smart Vibe Engine to map out Mussoorie's eeriest spots.",
            "accent": "#FB923C",
        },
        {
            "emoji": "🗺️",
            "big": "4 Hubs",
            "eyebrow": "🗺️ Know Before You Go · The 4 Hubs",
            "title": "Four Distinct Zones, One Ridge",
            "body": "Mussoorie's attractions cluster naturally into four hubs—knowing which hub matches your mood saves hours of mountain traffic.",
            "points": [
                "<b>🌲 Landour:</b> Quiet cantonment pines, Welsh roots (named after <i>Llanddowror</i>), Char Dukan pancakes, Kellogg Church, and Lal Tibba.",
                "<b>⛰️ Hathipaon:</b> Wild western ridge—George Everest, Cloud's End, Benog Sanctuary, Happy Valley, and the Bhadraj trek.",
                "<b>🛍️ Mall Road:</b> The lively town center—Savoy Hotel, Gun Hill cable car, Camel's Back Road, and evening street food.",
                "<b>💧 Barlowgunj:</b> Lush lower slopes on the Dehradun approach—Bhatta & Jharipani Falls, Mussoorie Lake, and hilltop temples.",
            ],
            "footer": "🎯 <b>Ready?</b> Head to the <b>Smart Vibe Engine</b> in the top dock to match your exact mood to these 4 hubs.",
            "accent": "#00F5D4",
        },
    ]

    total = len(STORY_CARDS)

    def prev_card():
        st.session_state.story_idx = (st.session_state.story_idx - 1) % total

    def next_card():
        st.session_state.story_idx = (st.session_state.story_idx + 1) % total

    def jump_card(i):
        st.session_state.story_idx = i

    idx = st.session_state.story_idx
    card = STORY_CARDS[idx]
    anim_class = "anim-a" if idx % 2 == 0 else "anim-b"
    points_html = "".join(f"<li>{p}</li>" for p in card["points"])
    progress_pct = int((idx + 1) / total * 100)
    year_cls = "era-year era-year-word" if len(card["big"]) > 5 else "era-year"

    rail = "".join(
        f"<div class='tl-node {'on' if i == idx else ''}' style='--c:{c['accent']};'>"
        f"<span class='tl-dot'></span><span class='tl-lab'>{c['big']}</span></div>"
        for i, c in enumerate(STORY_CARDS)
    )
    st.markdown(
        f"<div class='tl-rail'><div class='tl-line'><div class='tl-fill' style='width:{progress_pct}%;'></div></div>{rail}</div>",
        unsafe_allow_html=True,
    )

    left_arrow, center_stage, right_arrow = st.columns([0.55, 8.9, 0.55], vertical_alignment="center")

    with left_arrow:
        st.button("◀", on_click=prev_card, width="stretch", help="Previous story")

    with center_stage:
        st.markdown(
            f"<div class='era-shell {anim_class}' style='--accent-era:{card['accent']};'>"
            f"<div class='era'>"
            f"<div class='era-big'>"
            f"<div class='era-orbit'><div class='era-emoji'>{card['emoji']}</div></div>"
            f"<div class='{year_cls}'>{card['big']}</div>"
            f"</div>"
            f"<div>"
            f"<div class='era-eyebrow'>{card['eyebrow']} · {idx + 1} / {total}</div>"
            f"<p class='era-title'>{card['title']}</p>"
            f"<p class='era-body'>{card['body']}</p>"
            f"<ul class='era-points'>{points_html}</ul>"
            f"<div class='era-footer'>{card['footer']}</div>"
            f"</div></div></div>",
            unsafe_allow_html=True,
        )

    with right_arrow:
        st.button("▶", on_click=next_card, width="stretch", help="Next story")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    j_cols = st.columns(total, gap="small")
    for i, c in enumerate(STORY_CARDS):
        j_cols[i].button(
            f"{c['emoji']} {c['big']}",
            key=f"jump_story_{i}",
            width="stretch",
            on_click=jump_card,
            args=(i,),
        )

# =====================================================
# PAGE 2: SMART VIBE ENGINE (3D RIDGE + TAROT + CARDS)
# =====================================================
elif page == "🎯 Smart Vibe Engine":
    hero_slot = st.empty()

    preset_options = list(VIBE_PRESETS.keys())
    if hasattr(st, "pills"):
        _p = st.pills("⚡ Pick a mood — the whole observatory shifts colour", preset_options, default="Custom", key="preset_pills")
        preset_choice = _p or "Custom"
    else:
        preset_choice = st.radio("⚡ Quick Mood Presets", preset_options, horizontal=True)
    preset = VIBE_PRESETS[preset_choice]
    accent = PRESET_ACCENTS.get(preset_choice, "#F59E0B")
    set_theme_vars(accent)

    with hero_slot.container():
        render_scene(
            "Smart Vibe Engine",
            "Dial in your mood. Drag or swipe the 3D topographic ridge below—your top KNN matches fire light pillars into the sky.",
            accent=accent,
            chips=["⚡ Weighted KNN", "🪐 Touch 3D Ridge", "🔮 Live Tarot Persona", "🃏 Prismatic Cards"],
            icon="🎯",
            eyebrow=f"Mood · {preset_choice}",
            height=290,
        )

    c_left, c_right = st.columns([1, 1.55], gap="large")

    with c_left:
        try:
            deck = st.container(key="deck")
        except TypeError:
            deck = st.container()
        with deck:
            st.markdown("### 🎛️ Control Deck")
            st.markdown("**Target Vibe (1–10)**")
            s1, s2 = st.columns(2)
            u_t = s1.slider("⚡ Thrill", 1, 10, preset["Thrill"] if preset else 6)
            u_s = s2.slider("🌲 Seclusion", 1, 10, preset["Seclusion"] if preset else 7)
            u_d = s1.slider("🚗 Driving Difficulty", 1, 10, preset["Driving Diff."] if preset else 4)
            u_c = s2.slider("👥 Crowd Density", 1, 10, preset["Crowd Density"] if preset else 3)

            r1, r2 = st.columns([1.4, 1])
            current_hub = r1.selectbox("📍 Your Current Hub", sorted(locations_df["Optimized Hub"].unique()))
            top_n = r2.radio("Results per list", [2, 3], horizontal=True, index=0)

            with st.expander("⚖️ Fine-tune weights"):
                w1, w2 = st.columns(2)
                w_t = w1.slider("Thrill Weight", 0.5, 5.0, preset["w"][0] if preset else 2.5, 0.5)
                w_s = w2.slider("Seclusion Weight", 0.5, 5.0, preset["w"][1] if preset else 2.5, 0.5)
                w_d = w1.slider("Drive Weight", 0.5, 5.0, preset["w"][2] if preset else 1.5, 0.5)
                w_c = w2.slider("Crowd Weight", 0.5, 5.0, preset["w"][3] if preset else 1.5, 0.5)

    user_prefs = {
        "Thrill": u_t,
        "Seclusion": u_s,
        "Driving Diff.": u_d,
        "Crowd Density": u_c,
    }
    weights = {
        "Thrill": w_t,
        "Seclusion": w_s,
        "Driving Diff.": w_d,
        "Crowd Density": w_c,
    }

    engine = MussoorieVibeEngine(locations_df)
    scored_df = engine.score_all(user_prefs, weights)

    exact_matches = scored_df.head(top_n)
    near_you = scored_df[scored_df["Optimized Hub"] == current_hub].head(top_n)

    with c_right:
        render_3d_ridge(scored_df, user_prefs, exact_matches["Name"].tolist(), height=520)

    render_archetype_banner(u_t, u_s, u_d, u_c)

    render_section(f"🏆 Top {top_n} Exact Vibe Matches", "Best overall matches across all of Mussoorie based on your sliders.")
    exact_cols = st.columns(top_n, gap="medium")
    for i, (_, row) in enumerate(exact_matches.iterrows()):
        with exact_cols[i]:
            render_trading_card(row, i, delay=i * 0.14)
            trip_button(row, "exact_add", ("➕ Add to Trip", "✅ Saved to Trip"))
            with st.expander("📊 Vibe Radar"):
                st.plotly_chart(
                    create_radar_chart(row, user_prefs),
                    width="stretch",
                    key=f"radar_exact_{row['Name']}",
                )

    render_section(f"📍 Top {top_n} Near You", f"Closest vibe matches located right inside {current_hub}.")
    portal_html = "".join(
        f"<span class='portal {'on' if h == current_hub else ''}'>📍 {html_lib.escape(h)}</span>"
        for h in sorted(locations_df["Optimized Hub"].unique())
    )
    st.markdown(f"<div class='portals'>{portal_html}</div>", unsafe_allow_html=True)
    if near_you.empty:
        st.info(f"No locations found in {current_hub}.")
    else:
        near_cols = st.columns(top_n, gap="medium")
        for i, (_, row) in enumerate(near_you.iterrows()):
            with near_cols[i]:
                render_trading_card(row, i, delay=i * 0.14)
                trip_button(row, "near_add", ("➕ Add to Trip", "✅ Saved to Trip"))
                with st.expander("📊 Vibe Radar"):
                    st.plotly_chart(
                        create_radar_chart(row, user_prefs),
                        width="stretch",
                        key=f"radar_near_{row['Name']}",
                    )

    with st.expander("📡 Deep dive · vibe overlay & full leaderboard"):
        d1, d2 = st.columns(2, gap="large")
        with d1:
            render_section("📡 Vibe Overlay", "Your vibe (teal) against every top exact match.")
            st.plotly_chart(create_compare_radar(exact_matches, user_prefs), width="stretch", key="radar_compare_all")
        with d2:
            render_section("🏅 Top 8 Leaderboard", "How the best spots rank for your current vibe.")
            render_leaderboard(scored_df, n=8)

# =====================================================
# PAGE 3: DISCOVERY LAB (CUBIST GALLERY CARDS)
# =====================================================
elif page == "🗺️ Discovery Lab":
    set_theme_vars("#38BDF8")
    render_scene(
        "Location Discovery Lab",
        "Filter all 41 Mussoorie spots by hub, tag keywords, rating, crowd level and road comfort. Every spot has its own generative Cubist artwork.",
        accent="#38BDF8",
        chips=["🎨 Generative Cubist Art", "🔍 Search & Tags", "🃏 Flip / Full Mobile Cards", "🎲 Mountain Roulette"],
        icon="🗺️",
        eyebrow="Explore · Every spot on the ridge",
        height=290,
    )

    try:
        filt = st.container(key="filters")
    except TypeError:
        filt = st.container()
    with filt:
        f1, f2, f3, f4, f5 = st.columns([1.4, 1.3, 1, 1, 1])
        search_q = f1.text_input("🔍 Search name or tag", placeholder="e.g., waterfall, haunted, trek...")
        hub_filter = f2.multiselect(
            "📍 Hubs",
            sorted(locations_df["Optimized Hub"].unique()),
            default=sorted(locations_df["Optimized Hub"].unique()),
        )
        min_rating = f3.slider("⭐ Min Rating", 3.5, 5.0, 3.5, 0.1)
        max_crowd = f4.slider("👥 Max Crowd", 1, 10, 10)
        sort_by = f5.selectbox("Sort By", ["Initial Rating", "Seclusion", "Thrill", "Driving Diff."])

    filtered = locations_df[
        (locations_df["Optimized Hub"].isin(hub_filter))
        & (locations_df["Initial Rating"] >= min_rating)
        & (locations_df["Crowd Density"] <= max_crowd)
    ]

    if search_q.strip():
        mask = filtered["Name"].str.contains(search_q, case=False, na=False) | filtered[
            "Expert Tags"
        ].str.contains(search_q, case=False, na=False)
        filtered = filtered[mask]

    filtered = filtered.sort_values(by=sort_by, ascending=False)

    bar_l, bar_r = st.columns([3, 1], vertical_alignment="center")
    bar_l.caption(f"Showing **{len(filtered)}** of {len(locations_df)} locations")
    if bar_r.button("🎲 Mountain Roulette", width="stretch") and not filtered.empty:
        pick = filtered.sample(1).iloc[0]
        st.session_state.surprise_spot = pick["Name"]

    if st.session_state.surprise_spot and st.session_state.surprise_spot in filtered["Name"].values:
        gem = filtered[filtered["Name"] == st.session_state.surprise_spot].iloc[0]
        st.success(f"🎲 **Mountain Roulette Pick:** **{gem['Name']}** ({gem['Optimized Hub']}) · ⭐ {gem['Initial Rating']} — *{gem['Caution']}*")

    if filtered.empty:
        st.warning("No locations match your filters. Try loosening the crowd or rating sliders.")
    else:
        grid_cols = st.columns(3, gap="medium")
        for idx, (_, row) in enumerate(filtered.iterrows()):
            with grid_cols[idx % 3]:
                render_flip_card(row, delay=min((idx // 3) * 0.08, 0.6))
                trip_button(row, "disc_add", ("➕ Add to Trip", "✅ In My Trip"))
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# =====================================================
# PAGE 4: MY TRIP (BOARDING PASS + TRAIL + VINTAGE POSTER)
# =====================================================
elif page.startswith("🎒 My Trip"):
    set_theme_vars("#2DD4BF")
    render_scene(
        "My Mussoorie Itinerary",
        "Your shortlisted destinations grouped by hub, complete with a downloadable 1920s Art Deco travel poster.",
        accent="#2DD4BF",
        chips=["🎫 Stop Tickets", "🚠 Alpine Cable-Car Trail", "🖼️ PNG Travel Poster"],
        icon="🎒",
        eyebrow="Trip · Boarding now",
        height=270,
    )

    if not st.session_state.itinerary:
        st.info("Your trip list is currently empty. Head to **🎯 Smart Vibe Engine** or **🗺️ Discovery Lab** and click **➕ Add to Trip** on any spot!")
    else:
        trip_df = locations_df[locations_df["Name"].isin(st.session_state.itinerary)].copy()

        tiles = [
            ("Saved Stops", f"{len(trip_df)}"),
            ("Hubs Covered", f"{trip_df['Optimized Hub'].nunique()}"),
            ("Avg Drive Difficulty", f"{trip_df['Driving Diff.'].mean():.1f} / 10"),
            ("Avg Rating", f"⭐ {trip_df['Initial Rating'].mean():.2f}"),
        ]
        tiles_html = "".join(
            f"<div class='bp-tile' style='animation-delay:{i * 0.08:.2f}s;'><small>{lbl}</small><b>{val}</b></div>"
            for i, (lbl, val) in enumerate(tiles)
        )
        st.markdown(
            f"<div class='bpass'><div class='bp-main'>"
            f"<div class='bp-route'><div><small>FROM</small><b>YOUR BASECAMP</b></div><div class='bp-plane'>✈</div>"
            f"<div><small>TO</small><b>MUSSOORIE</b></div></div>"
            f"<div class='bp-grid'>{tiles_html}</div></div>"
            f"<div class='bp-stub'><div class='barcode'></div></div></div>",
            unsafe_allow_html=True,
        )

        ordered_groups = list(trip_df.groupby("Optimized Hub"))
        trail_stops = []
        for hub, group in ordered_groups:
            for _, r in group.iterrows():
                trail_stops.append((str(r["Name"]), HUB_COLORS.get(hub, "#F59E0B")))
        render_section("🚠 Your Alpine Ridge Trail", "Stops are ordered hub by hub, matching the tickets below.")
        render_trail(trail_stops, height=250)

        t_col, p_col = st.columns([1.45, 1], gap="large")
        with t_col:
            seat = 0
            for hub, group in ordered_groups:
                st.markdown(f"<div class='route-head'>✈ Route · {html_lib.escape(str(hub))} · {len(group)} stops</div>", unsafe_allow_html=True)
                for _, row in group.iterrows():
                    seat += 1
                    c_info, c_btn = st.columns([4.6, 1.2], vertical_alignment="center")
                    with c_info:
                        render_ticket(row, seat, delay=seat * 0.06)
                    with c_btn:
                        st.button(
                            "🗑️ Remove",
                            key=f"rm_{row['Name']}",
                            width="stretch",
                            on_click=toggle_itinerary,
                            args=(row["Name"],),
                        )
        with p_col:
            render_section("🖼️ Vintage Poster", "Download your custom 1920s Mussoorie expedition poster.")
            render_poster(trip_df)

        st.markdown("---")
        act1, act2 = st.columns([1, 1])
        csv_export = trip_df[
            ["Name", "Optimized Hub", "Initial Rating", "Thrill", "Seclusion", "Driving Diff.", "Crowd Density", "Caution"]
        ].to_csv(index=False)
        act1.download_button(
            "⬇️ Download Itinerary (CSV)",
            data=csv_export,
            file_name="mussoorie_trip_plan.csv",
            mime="text/csv",
            width="stretch",
        )
        if act2.button("🧹 Clear Entire Trip", width="stretch"):
            st.session_state.itinerary = []
            st.rerun()

# =====================================================
# PAGE 5: COMMUNITY LOUNGE (WAX-SEAL POSTCARDS)
# =====================================================
elif page == "💬 Community Lounge":
    set_theme_vars("#FB7185")
    render_scene(
        "Community Lounge",
        "Share trail conditions, hidden cafe tips and live ratings with fellow Mussoorie travelers — as wax-sealed postcards from the hills.",
        accent="#FB7185",
        chips=["✍️ Field Reports", "💌 Wax-Seal Postcards", "⭐ Community Ratings"],
        icon="💬",
        eyebrow="Community · Postcards from the ridge",
        height=280,
    )

    left_rev, right_rev = st.columns([1, 1.45], gap="large")

    with left_rev:
        render_section("✍️ Write a Postcard")
        with st.form("review_form", clear_on_submit=True):
            location = st.selectbox("Select Location", sorted(locations_df["Name"].unique()))
            rating = st.slider("Your Rating", 1, 5, 5)
            review = st.text_area("What should travelers know?", placeholder="Road condition, crowd level, best time to visit...")
            submitted = st.form_submit_button("🚀 Publish Review", width="stretch")

            if submitted:
                if review.strip():
                    conn.execute(
                        "INSERT INTO reviews (location, rating, review) VALUES (?, ?, ?)",
                        (location, rating, review.strip()),
                    )
                    conn.commit()
                    st.success(f"Review published for **{location}**!")
                    st.rerun()
                else:
                    st.error("Please write a short note before submitting.")

    with right_rev:
        render_section("📣 Live Traveler Feed")
        filter_options = ["All Locations"] + sorted(locations_df["Name"].unique().tolist())
        browse_loc = st.selectbox("Filter Feed by Location", filter_options)

        if browse_loc == "All Locations":
            rows = conn.execute(
                "SELECT location, rating, review, created_at FROM reviews ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT location, rating, review, created_at FROM reviews WHERE location=? ORDER BY id DESC",
                (browse_loc,),
            ).fetchall()

        if not rows:
            st.info("No community reviews yet for this selection. Be the first to share a tip!")
        else:
            avg_comm = np.mean([r[1] for r in rows])
            st.caption(f"Showing **{len(rows)}** review(s) · Average Community Score: **⭐ {avg_comm:.1f} / 5**")
            for i, (loc, rat, rev_text, ts) in enumerate(rows):
                stars = "★" * int(rat) + "☆" * (5 - int(rat))
                rot = [-0.9, 0.8, -0.5, 1.0][i % 4]
                st.markdown(
                    f"<div class='postcard' style='--rot:{rot}deg; animation-delay:{min(i * 0.08, 0.6):.2f}s;'>"
                    f"<div><div class='pc-msg'>“{html_lib.escape(str(rev_text))}”</div>"
                    f"<div class='pc-from'>— a fellow traveler · 🕒 {html_lib.escape(str(ts))}</div></div>"
                    f"<div class='pc-right'><div class='wax-seal'><big>{int(rat)}/5</big>{stars}</div>"
                    f"<div class='postmark'>{html_lib.escape(str(loc))}</div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# =====================================================
# FOOTER
# =====================================================
st.markdown(
    "<div class='app-footer'>🏔️ Mussoorie Vibe Engine · Built with Streamlit · Happy travels in the Queen of the Hills</div>",
    unsafe_allow_html=True,
)
