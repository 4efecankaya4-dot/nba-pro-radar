import os, json, math, requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta

st.set_page_config(
    page_title="NBA Pro Radar",
    page_icon="🏀",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Telefon ekranına tam uyumlu temiz koyu tasarım dokunuşları
st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 3rem; max-width: 720px;}
.stMetric {background-color: #161b22; padding: 10px; border-radius: 10px; border: 1px solid #30363d;}
.signal-green {background:#122b1d; border-left:4px solid #2ea043; padding:10px 12px; border-radius:8px; margin:6px 0;}
.signal-yellow {background:#2b2312; border-left:4px solid #d29922; padding:10px 12px; border-radius:8px; margin:6px 0;}
.signal-red {background:#2d1517; border-left:4px solid #f85149; padding:10px 12px; border-radius:8px; margin:6px 0;}
</style>
""", unsafe_allow_html=True)

DATA_FILE = "uygulama_verisi.json"
KASA_FILE = "sanal_kasa_defteri.json"

@st.cache_data(ttl=3600)
def load_paket():
    if not os.path.exists(DATA_FILE):
        return None
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def am_to_dec(val):
    try:
        v = float(str(val).replace("+", "").strip())
        if v >= 100: return round(1.0 + v / 100.0, 2)
        if v <= -100: return round(1.0 + 100.0 / abs(v), 2)
        if 1.01 <= v <= 50: return round(v, 2)
    except Exception:
        pass
    return None

@st.cache_data(ttl=300)
def fetch_upcoming_games():
    games = []
    now = datetime.utcnow()
    for off in [0, 1]:
        d_str = (now + timedelta(days=off)).strftime("%Y%m%d")
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
            r = requests.get(url, timeout=10).json()
            for ev in r.get("events", []):
                comp = ev["competitions"][0]
                st_type = comp["status"]["type"]
                if st_type.get("completed", False):
                    continue
                comps = comp.get("competitors", [])
                if len(comps) != 2:
                    continue
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away:
                    continue
                h_abbr = home["team"]["abbreviation"]
                a_abbr = away["team"]["abbreviation"]

                # Başlama saati (TR +3)
                try:
                    dt_utc = datetime.strptime(ev["date"][:16], "%Y-%m-%dT%H:%M")
                    dt_tr = (dt_utc + timedelta(hours=3)).strftime("%d.%m %H:%M")
                except Exception:
                    dt_tr = d_str

                # Oran ve barem özeti
                odds_list = comp.get("odds", [])
                vegas_ou, vegas_sp, vegas_det = None, None, ""
                h_ml, a_ml = None, None
                if odds_list:
                    o0 = odds_list[0]
                    vegas_ou = o0.get("overUnder")
                    vegas_det = o0.get("details", "")
                    if vegas_det and vegas_det.upper() != "EVEN":
                        parts = vegas_det.split()
                        if len(parts) == 2:
                            try:
                                sp_v = float(parts[1])
                                vegas_sp = sp_v if parts[0] == h_abbr else (-sp_v if parts[0] == a_abbr else None)
                            except Exception:
                                pass
                    elif vegas_det.upper() == "EVEN":
                        vegas_sp = 0.0
                    h_ml = am_to_dec((o0.get("homeTeamOdds") or {}).get("moneyLine"))
                    a_ml = am_to_dec((o0.get("awayTeamOdds") or {}).get("moneyLine"))

                games.append({
                    "id": str(ev["id"]),
                    "time_tr": dt_tr,
                    "home": h_abbr,
                    "away": a_abbr,
                    "home_name": home["team"].get("shortDisplayName", h_abbr),
                    "away_name": away["team"].get("shortDisplayName", a_abbr),
                    "vegas_ou": float(vegas_ou) if vegas_ou else None,
                    "vegas_sp": float(vegas_sp) if vegas_sp is not None else None,
                    "vegas_det": vegas_det,
                    "h_ml": h_ml,
                    "a_ml": a_ml,
                    "state": st_type.get("state", "pre")
                })
        except Exception:
            pass
    return games

@st.cache_data(ttl=300)
def fetch_game_injuries(event_id):
    inj_map = {}
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
        s = requests.get(url, timeout=10).json()
        for tb in s.get("injuries", []):
            abbr = tb.get("team", {}).get("abbreviation", "")
            plist = []
            for it in tb.get("injuries", []):
                st_str = it.get("status", "")
                if st_str in ("Out", "Doubtful", "Questionable"):
                    nm = it.get("athlete", {}).get("displayName", it.get("athlete", {}).get("shortName", ""))
                    tag = "YOK" if st_str == "Out" else ("ŞÜPHELİ" if st_str == "Doubtful" else "BELİRSİZ")
                    plist.append({"name": nm, "tag": tag, "is_out": st_str == "Out"})
            inj_map[abbr] = plist
    except Exception:
        pass
    return inj_map

@st.cache_data(ttl=300)
def fetch_recent_results():
    """Son 3 günün bitmiş NBA maçlarını otomatik sonuçlandırma için çeker."""
    results = {}
    now = datetime.utcnow()
    for off in [0, -1, -2, -3]:
        d_str = (now + timedelta(days=off)).strftime("%Y%m%d")
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
            r = requests.get(url, timeout=10).json()
            for ev in r.get("events", []):
                comp = ev["competitions"][0]
                if not comp["status"]["type"].get("completed", False):
                    continue
                comps = comp.get("competitors", [])
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away:
                    continue
                h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
                a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
                if len(h_ls) < 4 or len(a_ls) < 4:
                    continue
                results[str(ev["id"])] = {
                    "home": home["team"]["abbreviation"],
                    "away": away["team"]["abbreviation"],
                    "h_pts": float(home["score"]),
                    "a_pts": float(away["score"]),
                    "h_1h": h_ls[0] + h_ls[1],
                    "a_1h": a_ls[0] + a_ls[1],
                    "q1": h_ls[0] + a_ls[0],
                    "q2": h_ls[1] + a_ls[1],
                    "q3": h_ls[2] + a_ls[2],
                    "q4": h_ls[3] + a_ls[3],
                }
        except Exception:
            pass
    return results

def predict_match(paket, h_code, a_code, h_out_names=None, a_out_names=None, vegas_sp=None, vegas_ou=None):
    teams = paket["teams"]
    players = paket["players"]
    ht = teams.get(h_code)
    at = teams.get(a_code)
    if not ht or not at:
        return None

    # B2B yorgunluk kontrolü
    today_d = datetime.now().date()
    try:
        h_rest = (today_d - datetime.strptime(ht["last_date"], "%Y-%m-%d").date()).days
    except Exception:
        h_rest = 2
    try:
        a_rest = (today_d - datetime.strptime(at["last_date"], "%Y-%m-%d").date()).days
    except Exception:
        a_rest = 2
    h_b2b = 1 if h_rest == 1 else 0
    a_b2b = 1 if a_rest == 1 else 0

    # Eksik oyuncuların gerçek hücum ve savunma düşüşü (64.584 oyunculuk veritabanından)
    h_off_drop, h_def_drop = 0.0, 0.0
    a_off_drop, a_def_drop = 0.0, 0.0
    h_out_set = set(x.lower() for x in (h_out_names or []))
    a_out_set = set(x.lower() for x in (a_out_names or []))

    for p in players.get(h_code, []):
        if p["name"].lower() in h_out_set:
            h_off_drop += p["off_drop"]
            h_def_drop += p["def_drop"]
    for p in players.get(a_code, []):
        if p["name"].lower() in a_out_set:
            a_off_drop += p["off_drop"]
            a_def_drop += p["def_drop"]

    # Çekirdek V6/V8 Hibrit Skor Motoru
    exp_pace = (ht["pace"] + at["pace"]) / 2.0
    h_eff = (ht["off"] + at["def"]) / 2.0
    a_eff = (at["off"] + ht["def"]) / 2.0

    h_base = (exp_pace * h_eff / 100.0) * 0.55 + ((ht["pts"] + at["opp"]) / 2.0) * 0.45
    a_base = (exp_pace * a_eff / 100.0) * 0.55 + ((at["pts"] + ht["opp"]) / 2.0) * 0.45

    # Elo + Ev Sahibi + B2B + Sakatlık Düzeltmesi
    elo_margin = ((ht["elo"] - at["elo"]) / 25.0) + 2.4
    venue_margin = (ht["home_m"] - at["away_m"]) * 0.18
    raw_margin = (h_base - a_base) * 0.45 + elo_margin * 0.40 + venue_margin * 0.15
    b2b_adj = (a_b2b - h_b2b) * 1.8

    # Sakatlık etkisi: Hücum kaybı kendi skorunu düşürür, savunma kaybı rakibin skorunu artırır!
    h_score = (h_base + a_base) / 2.0 + (raw_margin + b2b_adj) / 2.0 - h_off_drop + a_def_drop
    a_score = (h_base + a_base) / 2.0 - (raw_margin + b2b_adj) / 2.0 - a_off_drop + h_def_drop

    tot = h_score + a_score
    margin = h_score - a_score

    # Çeyrek ve 1. Yarı DNA'sı (V8 Mantığı)
    q1 = ((ht["q1"] + at["oq1"] + at["q1"] + ht["oq1"]) / 2.0)
    q2 = ((ht["q2"] + at["oq2"] + at["q2"] + ht["oq2"]) / 2.0)
    q3 = ((ht["q3"] + at["oq3"] + at["q3"] + ht["oq3"]) / 2.0)
    q4 = ((ht["q4"] + at["oq4"] + at["q4"] + ht["oq4"]) / 2.0)
    q_sum = q1 + q2 + q3 + q4
    if q_sum > 0:
        scale = tot / q_sum
        q1, q2, q3, q4 = q1 * scale, q2 * scale, q3 * scale, q4 * scale
    h1_tot = q1 + q2

    # Olasılıklar
    p_hw = norm_cdf(margin / 13.5)
    p_aw = 1.0 - p_hw
    # Süper Favori İY/MS (1/1 veya 2/2) olasılığı
    p_11 = norm_cdf(margin / 13.5) * norm_cdf((margin * 0.52) / 9.2)
    p_22 = norm_cdf(-margin / 13.5) * norm_cdf((-margin * 0.52) / 9.2)
    # 1. Yarı kazanma olasılığı
    p_h1_win = norm_cdf((margin * 0.52) / 9.2)

    # Kanıtlanmış Sinyalleri Üret
    signals = []
    if vegas_sp is not None:
        v_fav = -vegas_sp
        if (margin >= 7.5 and v_fav >= 6.5):
            signals.append(("green", f"🔥 SÜPER FAVORİ İY/MS (1/1): {h_code} | Model %69+ sınıfında (Oran 1.48+ ise DEĞERLİ!)"))
        elif (margin <= -7.5 and v_fav <= -6.5):
            signals.append(("green", f"🔥 SÜPER FAVORİ İY/MS (2/2): {a_code} | Model %69+ sınıfında (Oran 1.48+ ise DEĞERLİ!)"))

        edge_sp = margin + vegas_sp
        if abs(edge_sp) >= 4.5:
            side = f"{h_code} ({vegas_sp:+.1f})" if edge_sp > 0 else f"{a_code} ({-vegas_sp:+.1f})"
            signals.append(("green", f"⚡ ERKEN HANDİKAP FIRSATI: {side} | Piyasadan {abs(edge_sp):.1f} sayı fark! (Sakatlık kontrolü yap)"))

    if vegas_ou is not None:
        ou_diff = tot - vegas_ou
        if ou_diff <= -4.0:
            signals.append(("green", f"🏀 ALT SİNYALİ ({vegas_ou} ALT): Model {abs(ou_diff):.1f} sayı düşük ({tot:.1f})"))
        elif ou_diff >= 5.0:
            signals.append(("yellow", f"🏀 ÜST SİNYALİ ({vegas_ou} ÜST): Model {ou_diff:.1f} sayı yüksek ({tot:.1f})"))

        # 2. Çeyrek Bench DNA Sinyali
        syn_q2 = vegas_ou * 0.249
        if q2 - syn_q2 <= -1.8:
            signals.append(("green", f"🔥 2. ÇEYREK ALT SİNYALİ: Tahmin {q2:.1f} (Piyasa ~{syn_q2:.1f}) | 2 sezonda %57.3!"))
        elif q2 - syn_q2 >= 1.8:
            signals.append(("green", f"✅ 2. ÇEYREK ÜST SİNYALİ: Tahmin {q2:.1f} (Piyasa ~{syn_q2:.1f}) | 2 sezonda %54.4!"))

        # 3. Çeyrek İddaa Barem Kontrolü
        if q3 >= 57.0:
            signals.append(("yellow", f"⏱️ 3. ÇEYREK İDDAA KONTROLÜ: Tahmin {q3:.1f} sayı! İddaa 3.Ç'yi 1.Ç/2.Ç'den düşük açtıysa ÜST kovala."))

    return {
        "h_score": round(h_score, 1), "a_score": round(a_score, 1),
        "tot": round(tot, 1), "margin": round(margin, 1),
        "h1_tot": round(h1_tot, 1),
        "q1": round(q1, 1), "q2": round(q2, 1), "q3": round(q3, 1), "q4": round(q4, 1),
        "p_hw": p_hw, "p_aw": p_aw, "p_11": p_11, "p_22": p_22, "p_h1_win": p_h1_win,
        "h_b2b": h_b2b, "a_b2b": a_b2b,
        "h_elo": ht["elo"], "a_elo": at["elo"],
        "h_off_drop": round(h_off_drop, 1), "a_off_drop": round(a_off_drop, 1),
        "signals": signals
    }

# Sanal Kasa ve Kupon Durumu (Session + JSON)
def load_kasa():
    if "kasa_data" not in st.session_state:
        if os.path.exists(KASA_FILE):
            try:
                with open(KASA_FILE, "r", encoding="utf-8") as f:
                    st.session_state.kasa_data = json.load(f)
            except Exception:
                st.session_state.kasa_data = {"baslangic": 10000.0, "bahisler": []}
        else:
            st.session_state.kasa_data = {"baslangic": 10000.0, "bahisler": []}
    if "kupon_ayaklar" not in st.session_state:
        st.session_state.kupon_ayaklar = []
    return st.session_state.kasa_data

def save_kasa(data):
    st.session_state.kasa_data = data
    try:
        with open(KASA_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# ==========================================================
# UYGULAMA BAŞLIĞI
# ==========================================================
paket = load_paket()
kasa = load_kasa()

st.markdown("## 🏀 NBA Pro Radar & Kasa Laboratuvarı")
if not paket:
    st.error("⚠️ `uygulama_verisi.json` dosyası bulunamadı! GitHub depona yüklediğinden emin ol.")
    st.stop()

st.caption(f"Veritabanı: {paket['total_games']:,} Maç | Son Güncelleme: {paket['updated_at']} | V6+V8 Hibrit Motor")

tab1, tab2, tab3, tab4 = st.tabs([
    "📡 Günün Radarı",
    "🧪 Sakatlık & Oran",
    "🎫 Kupon (2-6'lı)",
    "💰 Sanal Kasa"
])

games = fetch_upcoming_games()

# ==========================================================
# SEKME 1: GÜNÜN NBA RADARI
# ==========================================================
with tab1:
    if not games:
        st.info("Şu an yaklaşan NBA maçı görünmüyor (veya tüm maçlar bitti). Birazdan tekrar kontrol et.")
    else:
        st.write(f"**Yaklaşan {len(games)} NBA maçı tarandı:**")
        for g in games:
            inj = fetch_game_injuries(g["id"])
            h_outs = [x["name"] for x in inj.get(g["home"], []) if x["is_out"]]
            a_outs = [x["name"] for x in inj.get(g["away"], []) if x["is_out"]]
            pr = predict_match(paket, g["home"], g["away"], h_outs, a_outs, g["vegas_sp"], g["vegas_ou"])
            if not pr:
                continue

            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {g['home']} vs {g['away']}")
                c2.caption(f"🕒 {g['time_tr']}")

                b_txt = f"Elo: {pr['h_elo']:.0f} vs {pr['a_elo']:.0f}"
                if pr["h_b2b"]: b_txt += f" | ⚠️ **{g['home']} B2B YORGUN**"
                if pr["a_b2b"]: b_txt += f" | ⚠️ **{g['away']} B2B YORGUN**"
                st.caption(b_txt)

                m1, m2, m3 = st.columns(3)
                m1.metric("Tahmini Skor", f"{pr['h_score']:.0f} - {pr['a_score']:.0f}")
                m2.metric("Toplam / Barem", f"{pr['tot']:.1f}", f"Vegas: {g['vegas_ou'] or '-'}")
                m3.metric("Kazanma %", f"%{pr['p_hw']*100:.0f} / %{pr['p_aw']*100:.0f}", g["vegas_det"] or "Barem yok")

                st.caption(f"⏱️ **1Y:** {pr['h1_tot']:.1f} | **Çeyrekler:** 1Ç:{pr['q1']:.1f} • 2Ç:{pr['q2']:.1f} • 3Ç:{pr['q3']:.1f} • 4Ç:{pr['q4']:.1f}")

                if g["h_ml"] and g["a_ml"]:
                    st.caption(f"🌍 Global MS Oranları: {g['home']} `{g['h_ml']:.2f}` | {g['away']} `{g['a_ml']:.2f}`")

                # Sakatlık Özeti
                if inj.get(g["home"]):
                    st.caption(f"🏥 {g['home']}: " + ", ".join(f"{x['name']}({x['tag']})" for x in inj[g["home"]][:4]))
                if inj.get(g["away"]):
                    st.caption(f"🏥 {g['away']}: " + ", ".join(f"{x['name']}({x['tag']})" for x in inj[g["away"]][:4]))

                # Kanıtlanmış Sinyaller
                if pr["signals"]:
                    for sev, msg in pr["signals"]:
                        st.markdown(f"<div class='signal-{sev}'>{msg}</div>", unsafe_allow_html=True)
                else:
                    st.caption("➖ Net bir avantaj sinyali yok (Piyasa dengeli).")

# ==========================================================
# SEKME 2: SAKATLIK & İDDAA ORAN KONTROL LABORATUVARI
# ==========================================================
with tab2:
    st.markdown("### 🧪 Canlı Sakatlık & Gerçek İddaa Oran Kontrolü")
    if games:
        g_labels = [f"{g['home']} vs {g['away']} ({g['time_tr']})" for g in games]
        sel_idx = st.selectbox("Maç Seç:", range(len(games)), format_func=lambda i: g_labels[i])
        sg = games[sel_idx]
        h_code, a_code = sg["home"], sg["away"]
        inj = fetch_game_injuries(sg["id"])
        def_h_out = [x["name"] for x in inj.get(h_code, []) if x["is_out"]]
        def_a_out = [x["name"] for x in inj.get(a_code, []) if x["is_out"]]
        v_sp, v_ou = sg["vegas_sp"], sg["vegas_ou"]
        ev_id = sg["id"]
    else:
        t_list = sorted(paket["teams"].keys())
        c1, c2 = st.columns(2)
        h_code = c1.selectbox("Ev Sahibi", t_list, index=0)
        a_code = c2.selectbox("Deplasman", t_list, index=1)
        def_h_out, def_a_out, v_sp, v_ou, ev_id = [], [], None, None, "manual"

    # Sakat Oyuncu Seçimi (64.584 oyunculuk veritabanından)
    st.markdown("**🏥 Kadroda Olmayan (YOK) Oyuncuları İşaretle:**")
    c_h, c_a = st.columns(2)
    h_plist = [p["name"] for p in paket["players"].get(h_code, [])]
    a_plist = [p["name"] for p in paket["players"].get(a_code, [])]
    h_def_sel = [n for n in h_plist if any(d.lower() in n.lower() or n.lower() in d.lower() for d in def_h_out)]
    a_def_sel = [n for n in a_plist if any(d.lower() in n.lower() or n.lower() in d.lower() for d in def_a_out)]

    h_out_sel = c_h.multiselect(f"{h_code} Eksikler", h_plist, default=h_def_sel)
    a_out_sel = c_a.multiselect(f"{a_code} Eksikler", a_plist, default=a_def_sel)

    pr = predict_match(paket, h_code, a_code, h_out_sel, a_out_sel, v_sp, v_ou)
    if pr:
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{h_code} - {a_code}", f"{pr['h_score']:.1f} - {pr['a_score']:.1f}")
        m2.metric("Toplam / 1Y", f"{pr['tot']:.1f} / {pr['h1_tot']:.1f}")
        m3.metric("Sakatlık Etkisi", f"-{pr['h_off_drop']} / -{pr['a_off_drop']} sy")

        st.markdown("---")
        st.markdown("### 🎯 İddaa Oranını Test Et (+EV Ölçer)")
        pazar = st.selectbox("Bahis Dalı Seç:", [
            "Süper Favori İY/MS (1/1)", "Süper Favori İY/MS (2/2)",
            "Maç Sonucu 1 (Ev)", "Maç Sonucu 2 (Dep)",
            "Maç Toplam ÜST", "Maç Toplam ALT",
            "1. Yarı ÜST", "1. Yarı ALT",
            "2. Çeyrek ALT", "2. Çeyrek ÜST",
            "3. Çeyrek ÜST", "3. Çeyrek ALT",
            "Handikap Ev", "Handikap Dep"
        ])

        col_b, col_o, col_g = st.columns(3)
        barem = 0.0
        if any(k in pazar for k in ("ÜST", "ALT", "Handikap")):
            def_b = (v_ou or pr["tot"]) if "Maç Toplam" in pazar else (
                    pr["h1_tot"] if "1. Yarı" in pazar else (
                    pr["q2"] if "2. Çeyrek" in pazar else (
                    pr["q3"] if "3. Çeyrek" in pazar else (v_sp or 0.0))))
            barem = col_b.number_input("İddaa Baremi:", value=float(round(def_b * 2) / 2), step=0.5)
        else:
            col_b.write("Barem: Yok")

        iddaa_o = col_o.number_input("İddaa Oranı:", min_value=1.01, max_value=25.0, value=1.65, step=0.02)
        global_o = col_g.number_input("Global Oran (Ops.):", min_value=1.01, max_value=25.0, value=1.90, step=0.02)

        # Seçilen pazarın gerçek olasılığını hesapla
        if pazar == "Süper Favori İY/MS (1/1)": prob = pr["p_11"]
        elif pazar == "Süper Favori İY/MS (2/2)": prob = pr["p_22"]
        elif pazar == "Maç Sonucu 1 (Ev)": prob = pr["p_hw"]
        elif pazar == "Maç Sonucu 2 (Dep)": prob = pr["p_aw"]
        elif pazar == "Maç Toplam ÜST": prob = 1.0 - norm_cdf((barem - pr["tot"]) / 17.8)
        elif pazar == "Maç Toplam ALT": prob = norm_cdf((barem - pr["tot"]) / 17.8)
        elif pazar == "1. Yarı ÜST": prob = 1.0 - norm_cdf((barem - pr["h1_tot"]) / 11.8)
        elif pazar == "1. Yarı ALT": prob = norm_cdf((barem - pr["h1_tot"]) / 11.8)
        elif pazar == "2. Çeyrek ALT": prob = norm_cdf((barem - pr["q2"]) / 8.2)
        elif pazar == "2. Çeyrek ÜST": prob = 1.0 - norm_cdf((barem - pr["q2"]) / 8.2)
        elif pazar == "3. Çeyrek ÜST": prob = 1.0 - norm_cdf((barem - pr["q3"]) / 8.2)
        elif pazar == "3. Çeyrek ALT": prob = norm_cdf((barem - pr["q3"]) / 8.2)
        elif pazar == "Handikap Ev": prob = 1.0 - norm_cdf((-barem - pr["margin"]) / 13.5)
        else: prob = norm_cdf((-barem - pr["margin"]) / 13.5)

        donus_id = prob * iddaa_o * 100.0
        donus_gl = prob * global_o * 100.0
        adil_oran = round(1.0 / max(0.05, prob), 2)

        if donus_id >= 103:
            st.markdown(f"<div class='signal-green'>🟢 <b>DEĞERLİ FIRSAT!</b> Model İhtimali: <b>%{prob*100:.1f}</b> (Adil Oran: {adil_oran})<br>İddaa ({iddaa_o:.2f}) -> 100 TL'ye <b>{donus_id:.1f} TL</b> | Global ({global_o:.2f}) -> <b>{donus_gl:.1f} TL</b></div>", unsafe_allow_html=True)
        elif donus_id >= 98:
            st.markdown(f"<div class='signal-yellow'>🟡 <b>SINIRDA:</b> Model İhtimali: <b>%{prob*100:.1f}</b> (Adil Oran: {adil_oran})<br>İddaa ({iddaa_o:.2f}) -> 100 TL'ye <b>{donus_id:.1f} TL</b> | Global ({global_o:.2f}) -> <b>{donus_gl:.1f} TL</b></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='signal-red'>🔴 <b>KASA TUZAĞI (PAS GEÇ):</b> Model İhtimali: <b>%{prob*100:.1f}</b> (Adil Oran: {adil_oran})<br>İddaa ({iddaa_o:.2f}) -> 100 TL'ye <b>{donus_id:.1f} TL</b> | Global ({global_o:.2f}) -> <b>{donus_gl:.1f} TL</b></div>", unsafe_allow_html=True)

        b1, b2 = st.columns(2)
        if b1.button("🎫 Kupona Ekle", use_container_width=True):
            st.session_state.kupon_ayaklar.append({
                "event_id": ev_id, "mac": f"{h_code}-{a_code}",
                "pazar": pazar, "barem": barem,
                "iddaa_o": iddaa_o, "global_o": global_o, "prob": round(prob, 4)
            })
            st.success("Kupon Laboratuvarına eklendi! (3. Sekmeye geç)")

        if b2.button("💰 Tekli Sanal Kasa (250 TL)", use_container_width=True):
            kasa["bahisler"].append({
                "tarih": datetime.now().strftime("%d.%m %H:%M"),
                "tip": "Tekli",
                "dal": pazar,
                "detay": f"{h_code}-{a_code} | {pazar} ({barem if barem else '-'})",
                "event_id": ev_id, "barem": barem,
                "iddaa_o": iddaa_o, "global_o": global_o,
                "tutar": 250.0, "durum": "Bekliyor"
            })
            save_kasa(kasa)
            st.success("Sanal Kasaya kaydedildi! (4. Sekmeden takip et)")

# ==========================================================
# SEKME 3: 2'Lİ - 6'LI KUPON LABORATUVARI
# ==========================================================
with tab3:
    st.markdown("### 🎫 2'li – 6'lı Kupon Laboratuvarı")
    ayaklar = st.session_state.kupon_ayaklar
    if not ayaklar:
        st.info("Kuponun şu an boş. **2. Sekmeden (Sakatlık & Oran)** maç seçip 'Kupona Ekle' butonuna bas.")
    else:
        top_o_id, top_o_gl, top_prob = 1.0, 1.0, 1.0
        tuzak_var = False
        for i, a in enumerate(ayaklar):
            ev_ayak = a["prob"] * a["iddaa_o"] * 100
            top_o_id *= a["iddaa_o"]
            top_o_gl *= a["global_o"]
            top_prob *= a["prob"]
            if ev_ayak < 98: tuzak_var = True
            c1, c2 = st.columns([5, 1])
            c1.write(f"**{i+1}. {a['mac']}** — {a['pazar']} ({a['barem'] if a['barem'] else '-'}) | Oran: `{a['iddaa_o']:.2f}` | İhtimal: `%{a['prob']*100:.0f}`")
            if c2.button("🗑️", key=f"del_{i}"):
                ayaklar.pop(i)
                st.rerun()

        st.divider()
        bek_id = top_prob * top_o_id * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam Oran", f"{top_o_id:.2f}")
        m2.metric("Tutma Şansı", f"%{top_prob*100:.1f}")
        m3.metric("100 TL'ye Dönüş", f"{bek_id:.1f} TL")

        if tuzak_var:
            st.warning("⚠️ Kuponunun içinde tek başına zararlı (kasa tuzağı) bir ayak var! Zararlı ayak kombineyi aşağı çeker.")

        tutar = st.number_input("Sanal Kupon Tutarı (TL):", min_value=50, max_value=5000, value=250, step=50)
        c_k1, c_k2 = st.columns(2)
        if c_k1.button("💾 Bu Kuponu Sanal Kasaya Kaydet", use_container_width=True):
            ozet = " + ".join(f"{x['mac']}({x['pazar']})" for x in ayaklar)
            kasa["bahisler"].append({
                "tarih": datetime.now().strftime("%d.%m %H:%M"),
                "tip": f"{len(ayaklar)}'li Kombine",
                "dal": f"{len(ayaklar)}'li Kombine",
                "detay": ozet,
                "event_id": "kombine", "barem": 0,
                "iddaa_o": round(top_o_id, 2), "global_o": round(top_o_gl, 2),
                "tutar": float(tutar), "durum": "Bekliyor"
            })
            save_kasa(kasa)
            st.session_state.kupon_ayaklar = []
            st.success("Kupon Sanal Kasaya kaydedildi!")
            st.rerun()
        if c_k2.button("🧹 Kuponu Temizle", use_container_width=True):
            st.session_state.kupon_ayaklar = []
            st.rerun()

# ==========================================================
# SEKME 4: 1 AYLIK SANAL KASA (İDDAA vs GLOBAL)
# ==========================================================
with tab4:
    st.markdown("### 💰 1 Aylık Sanal Kasa Defteri")
    bahisler = kasa["bahisler"]

    # Otomatik Sonuçlandırma Butonu (Tekli bahisler için)
    if st.button("🔄 Dün Geceyi ESPN'den Otomatik Kontrol Et", use_container_width=True):
        res_map = fetch_recent_results()
        guncel = 0
        for b in bahisler:
            if b["durum"] != "Bekliyor" or b.get("event_id") not in res_map:
                continue
            r = res_map[b["event_id"]]
            p, br = b["dal"], float(b.get("barem", 0))
            won = None
            if p == "Maç Sonucu 1 (Ev)": won = r["h_pts"] > r["a_pts"]
            elif p == "Maç Sonucu 2 (Dep)": won = r["a_pts"] > r["h_pts"]
            elif p == "Süper Favori İY/MS (1/1)": won = (r["h_1h"] > r["a_1h"]) and (r["h_pts"] > r["a_pts"])
            elif p == "Süper Favori İY/MS (2/2)": won = (r["a_1h"] > r["h_1h"]) and (r["a_pts"] > r["h_pts"])
            elif p == "Maç Toplam ÜST": won = (r["h_pts"] + r["a_pts"]) > br
            elif p == "Maç Toplam ALT": won = (r["h_pts"] + r["a_pts"]) < br
            elif p == "1. Yarı ÜST": won = (r["h_1h"] + r["a_1h"]) > br
            elif p == "1. Yarı ALT": won = (r["h_1h"] + r["a_1h"]) < br
            elif p == "2. Çeyrek ALT": won = r["q2"] < br
            elif p == "2. Çeyrek ÜST": won = r["q2"] > br
            elif p == "3. Çeyrek ÜST": won = r["q3"] > br
            elif p == "3. Çeyrek ALT": won = r["q3"] < br
            elif p == "Handikap Ev": won = (r["h_pts"] + br) > r["a_pts"]
            elif p == "Handikap Dep": won = (r["a_pts"] + br) > r["h_pts"]
            if won is not None:
                b["durum"] = "Kazandı" if won else "Kaybetti"
                guncel += 1
        save_kasa(kasa)
        st.success(f"{guncel} maç otomatik sonuçlandırıldı!")
        st.rerun()

    # Çift Kasa Hesabı (İddaa vs Global)
    k_id = kasa["baslangic"]
    k_gl = kasa["baslangic"]
    biten = [b for b in bahisler if b["durum"] in ("Kazandı", "Kaybetti")]
    for b in biten:
        k_id -= b["tutar"]
        k_gl -= b["tutar"]
        if b["durum"] == "Kazandı":
            k_id += b["tutar"] * b["iddaa_o"]
            k_gl += b["tutar"] * b["global_o"]

    m1, m2, m3 = st.columns(3)
    m1.metric("İddaa Sanal Kasa", f"{k_id:,.0f} TL", f"{k_id - kasa['baslangic']:+,.0f} TL")
    m2.metric("Global Sanal Kasa", f"{k_gl:,.0f} TL", f"{k_gl - kasa['baslangic']:+,.0f} TL")
    kazanan = sum(1 for b in biten if b["durum"] == "Kazandı")
    m3.metric("Biten / Tutan", f"{kazanan} / {len(biten)}", f"%{kazanan/len(biten)*100:.0f}" if biten else "-")

    # Dal Bazlı Kâr Röntgeni
    if biten:
        st.markdown("#### 📊 Hangi Dal Para Kazandırıyor?")
        df_b = pd.DataFrame(biten)
        df_b["kar_id"] = np.where(df_b["durum"]=="Kazandı", df_b["tutar"]*(df_b["iddaa_o"]-1), -df_b["tutar"])
        df_b["kar_gl"] = np.where(df_b["durum"]=="Kazandı", df_b["tutar"]*(df_b["global_o"]-1), -df_b["tutar"])
        ozet_dal = df_b.groupby("dal").agg(Adet=("durum","count"), İddaa_Kâr=("kar_id","sum"), Global_Kâr=("kar_gl","sum")).reset_index()
        st.dataframe(ozet_dal, use_container_width=True, hide_index=True)

    st.markdown("#### 📝 Kayıtlı Kuponlar")
    if not bahisler:
        st.info("Henüz sanal kupon yok. 2. veya 3. sekmeden ilk sanal kuponunu ekle!")
    else:
        for i in range(len(bahisler)-1, -1, -1):
            b = bahisler[i]
            ikon = "⏳" if b["durum"]=="Bekliyor" else ("✅" if b["durum"]=="Kazandı" else "❌")
            with st.container(border=True):
                st.write(f"{ikon} **{b['tarih']}** | {b['detay']}")
                st.caption(f"Tutar: {b['tutar']:.0f} TL | İddaa: `{b['iddaa_o']:.2f}` | Global: `{b['global_o']:.2f}` | Durum: **{b['durum']}**")
                if b["durum"] == "Bekliyor":
                    c1, c2, c3 = st.columns(3)
                    if c1.button("✅ Kazandı", key=f"w_{i}"):
                        b["durum"] = "Kazandı"; save_kasa(kasa); st.rerun()
                    if c2.button("❌ Kaybetti", key=f"l_{i}"):
                        b["durum"] = "Kaybetti"; save_kasa(kasa); st.rerun()
                    if c3.button("🗑️ Sil", key=f"x_{i}"):
                        bahisler.pop(i); save_kasa(kasa); st.rerun()

    st.divider()
    st.caption("💡 İpucu: Streamlit uyku moduna geçerse sanal kasa defterin silinmesin diye ara sıra yedeğini telefonuna indir:")
    st.download_button("📥 Sanal Kasa Yedeğini İndir", data=json.dumps(kasa, ensure_ascii=False, indent=2), file_name="sanal_kasa_yedek.json", use_container_width=True)
    yukle = st.file_uploader("📤 Eski Yedeği Geri Yükle", type=["json"])
    if yukle is not None:
        try:
            save_kasa(json.load(yukle))
            st.success("Yedek geri yüklendi!")
            st.rerun()
        except Exception:
            st.error("Dosya okunamadı.")
