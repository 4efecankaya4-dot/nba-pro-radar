import os, json, math, copy, requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta

st.set_page_config(
    page_title="NBA Pro Radar V2",
    page_icon="🏀",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Modern Koyu Mobil Tasarım
st.markdown("""
<style>
.block-container {padding-top: 0.9rem; padding-bottom: 3.5rem; max-width: 720px;}
.stMetric {background-color: #161b22; padding: 10px 12px; border-radius: 10px; border: 1px solid #30363d;}
.sig-green  {background:#102a1c; border-left:4px solid #2ea043; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.92rem;}
.sig-gold   {background:#2a2210; border-left:4px solid #e3b341; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.92rem;}
.sig-red    {background:#2d1416; border-left:4px solid #f85149; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.92rem;}
.sig-blue   {background:#102235; border-left:4px solid #58a6ff; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.92rem;}
.hero-box   {background:linear-gradient(135deg, #161b22 0%, #1c2430 100%); border:1px solid #388bfd55; padding:12px 14px; border-radius:12px; margin-bottom:12px;}
</style>
""", unsafe_allow_html=True)

DATA_FILE = "uygulama_verisi.json"
KASA_FILE = "sanal_kasa_defteri.json"

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def am_to_dec(val):
    try:
        s = str(val).strip().upper()
        if s in ("EVEN", "EV", "PK", "PICK"):
            return 2.00
        v = float(s.replace("+", ""))
        if v >= 100: return round(1.0 + v / 100.0, 2)
        if v <= -100: return round(1.0 + 100.0 / abs(v), 2)
        if 1.01 <= v <= 50: return round(v, 2)
    except Exception:
        pass
    return None

def quarter_kelly_stake(prob, odd, bankroll, max_pct=0.04):
    """Çeyrek Kelly formülü: kasanın maks %4'ü tavanıyla akıllı tutar önerir."""
    if odd is None or odd <= 1.01 or prob <= 0.01 or bankroll <= 0:
        return 0.0
    b = odd - 1.0
    f = (b * prob - (1.0 - prob)) / b
    if f <= 0.015:  # En az %1.5 kenar yoksa 0 TL (PAS)
        return 0.0
    qk = min(f * 0.25, max_pct)
    raw = bankroll * qk
    return max(20.0, round(raw / 10.0) * 10.0)

# ==========================================================
# 1) OTOMATİK CANLI VERİ SENKRONİZASYONU (COLAB'A DÖNMEK YOK!)
# ==========================================================
@st.cache_data(ttl=1800)
def load_and_sync_paket():
    if not os.path.exists(DATA_FILE):
        return None, 0
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        base_paket = json.load(f)

    paket = copy.deepcopy(base_paket)
    teams = paket["teams"]
    for tc, td in teams.items():
        td.setdefault("recent_dates", [td.get("last_date", "")])

    try:
        last_dt = datetime.strptime(paket["updated_at"], "%Y-%m-%d").date()
    except Exception:
        return paket, 0

    us_today = (datetime.utcnow() - timedelta(hours=5)).date()
    gap_days = (us_today - last_dt).days
    if gap_days <= 0:
        return paket, 0

    # Maksimum 21 günlük farkı canlı güncelle (uygulama yavaşlamasın)
    start_dt = max(last_dt + timedelta(days=1), us_today - timedelta(days=21))
    added = 0
    cur_d = start_dt
    while cur_d <= us_today:
        d_str = cur_d.strftime("%Y%m%d")
        d_iso = cur_d.strftime("%Y-%m-%d")
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
            r = requests.get(url, timeout=8).json()
            for ev in r.get("events", []):
                comp = ev["competitions"][0]
                if not comp["status"]["type"].get("completed", False):
                    continue
                comps = comp.get("competitors", [])
                if len(comps) != 2:
                    continue
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away:
                    continue
                h = home["team"]["abbreviation"]
                a = away["team"]["abbreviation"]
                if h not in teams or a not in teams:
                    continue
                h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
                a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
                if len(h_ls) < 4 or len(a_ls) < 4:
                    continue
                h_pts, a_pts = float(home["score"]), float(away["score"])
                h_reg = sum(h_ls[:4])
                a_reg = sum(a_ls[:4])
                mg = h_pts - a_pts

                # Elo Güncelle
                he, ae = teams[h]["elo"], teams[a]["elo"]
                exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + 63.0)) / 400.0))
                act_h = 1.0 if mg > 0 else 0.0
                k = 23.0 * ((abs(mg) + 3.0) ** 0.78) / max(3.0, 7.2 + 0.0055 * abs(he - ae))
                teams[h]["elo"] = round(he + k * (act_h - exp_h), 1)
                teams[a]["elo"] = round(ae + k * ((1.0 - act_h) - (1.0 - exp_h)), 1)

                # Kayan Ortalamaları Yumuşak Güncelle (EWMA alpha=0.16)
                al = 0.16
                for tc, is_h, pts, opp, ql, oql, mv in [
                    (h, True,  h_reg, a_reg, h_ls[:4], a_ls[:4], mg),
                    (a, False, a_reg, h_reg, a_ls[:4], h_ls[:4], -mg),
                ]:
                    t = teams[tc]
                    t["last_date"] = d_iso
                    t["last_margin"] = round(mv, 1)
                    t["recent_dates"] = (t.get("recent_dates", []) + [d_iso])[-6:]
                    t["pts"] = round((1-al)*t["pts"] + al*pts, 2)
                    t["opp"] = round((1-al)*t["opp"] + al*opp, 2)
                    for qi in range(4):
                        t[f"q{qi+1}"]  = round((1-al)*t[f"q{qi+1}"]  + al*ql[qi], 2)
                        t[f"oq{qi+1}"] = round((1-al)*t[f"oq{qi+1}"] + al*oql[qi], 2)
                    t["h1"]  = round(t["q1"] + t["q2"], 2)
                    t["oh1"] = round(t["oq1"] + t["oq2"], 2)
                    if is_h: t["home_m"] = round((1-al)*t["home_m"] + al*mv, 2)
                    else:    t["away_m"] = round((1-al)*t["away_m"] + al*mv, 2)
                added += 1
        except Exception:
            pass
        cur_d += timedelta(days=1)

    if added > 0:
        paket["updated_at"] = us_today.strftime("%Y-%m-%d")
        paket["total_games"] = int(paket.get("total_games", 0)) + added
    return paket, added

# ==========================================================
# 2) ESPN CANLI MAÇLAR, SAKATLIKLAR & SONUÇLAR (ABD SAAT DÜZELTMELİ)
# ==========================================================
@st.cache_data(ttl=300)
def fetch_upcoming_games():
    games = []
    seen_ids = set()
    us_now = datetime.utcnow() - timedelta(hours=5)
    for off in [0, 1]:
        d_str = (us_now + timedelta(days=off)).strftime("%Y%m%d")
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
            r = requests.get(url, timeout=10).json()
            for ev in r.get("events", []):
                eid = str(ev["id"])
                if eid in seen_ids:
                    continue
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

                try:
                    dt_utc = datetime.strptime(ev["date"][:16], "%Y-%m-%dT%H:%M")
                    dt_tr_obj = dt_utc + timedelta(hours=3)
                    dt_tr = dt_tr_obj.strftime("%d.%m %H:%M")
                    game_us_date = (dt_utc - timedelta(hours=5)).date()
                except Exception:
                    dt_tr = d_str
                    game_us_date = us_now.date()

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

                seen_ids.add(eid)
                games.append({
                    "id": eid, "time_tr": dt_tr, "us_date": game_us_date.strftime("%Y-%m-%d"),
                    "home": h_abbr, "away": a_abbr,
                    "vegas_ou": float(vegas_ou) if vegas_ou else None,
                    "vegas_sp": float(vegas_sp) if vegas_sp is not None else None,
                    "vegas_det": vegas_det, "h_ml": h_ml, "a_ml": a_ml,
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
                    tag = "YOK" if st_str == "Out" else ("ŞÜPH" if st_str == "Doubtful" else "BELİR")
                    plist.append({"name": nm, "tag": tag, "is_out": st_str == "Out"})
            inj_map[abbr] = plist
    except Exception:
        pass
    return inj_map

@st.cache_data(ttl=300)
def fetch_recent_results():
    results = {}
    us_now = datetime.utcnow() - timedelta(hours=5)
    for off in [0, -1, -2, -3, -4]:
        d_str = (us_now + timedelta(days=off)).strftime("%Y%m%d")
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
                    "h_pts": float(home["score"]), "a_pts": float(away["score"]),
                    "h_1h": h_ls[0] + h_ls[1], "a_1h": a_ls[0] + a_ls[1],
                    "q1": h_ls[0] + a_ls[0], "q2": h_ls[1] + a_ls[1],
                    "q3": h_ls[2] + a_ls[2], "q4": h_ls[3] + a_ls[3],
                }
        except Exception:
            pass
    return results

# ==========================================================
# 3) V2 PRO TAHMİN MOTORU (AKILLI SAKATLIK + TATLI BÖLGE + 3-in-4)
# ==========================================================
def calc_fatigue(team_dict, game_us_date_str):
    try:
        gd = datetime.strptime(game_us_date_str, "%Y-%m-%d").date()
        ld = datetime.strptime(team_dict["last_date"], "%Y-%m-%d").date()
        rest = max(1, (gd - ld).days)
    except Exception:
        rest = 2
    b2b = 1 if rest == 1 else 0
    g_in_4 = 0
    try:
        gd = datetime.strptime(game_us_date_str, "%Y-%m-%d").date()
        for ds in set(team_dict.get("recent_dates", [])):
            if not ds: continue
            dd = datetime.strptime(ds, "%Y-%m-%d").date()
            if 1 <= (gd - dd).days <= 3:
                g_in_4 += 1
    except Exception:
        pass
    is_3in4 = 1 if g_in_4 >= 2 else 0
    return rest, b2b, is_3in4

def calc_smart_injury_impact(player_list, out_names, fresh_mode=False):
    """
    İKAME OYUNCU & AZALAN ETKİ MOTORU:
    - Uzun süreli sakatları iki kez kesmeyi önler.
    - Birden fazla oyuncu eksikse yedeklerin şut payını hesaba katar (azalan ağırlık).
    - Takım başına sert tavan koyar (bir daha sahte -25 sayı çöküşü olmaz!).
    """
    if not out_names:
        return 0.0, 0.0, []
    out_low = [x.lower() for x in out_names]
    matched = []
    for p in player_list:
        pn = p["name"].lower()
        if any(pn == o or pn in o or o in pn for o in out_low):
            matched.append(p)
    if not matched:
        return 0.0, 0.0, []

    matched.sort(key=lambda x: x["off_drop"], reverse=True)
    # Taze sakat (kullanıcı 2. sekmede seçtiyse) tam ikame katsayısı; Radarda temkinli katsayı
    weights = [0.60, 0.35, 0.20, 0.10, 0.05] if fresh_mode else [0.32, 0.18, 0.10, 0.05, 0.03]

    off_d, def_d = 0.0, 0.0
    for idx, p in enumerate(matched[:5]):
        w = weights[idx]
        off_d += p["off_drop"] * w
        def_d += p["def_drop"] * w

    # Gerçekçi NBA Tavan Sınırı (En ağır kadro krizi bile toplamı 25 sayı çökermez!)
    max_off = 6.5 if fresh_mode else 4.2
    max_def = 3.2 if fresh_mode else 2.2
    return round(min(off_d, max_off), 2), round(min(def_d, max_def), 2), matched

def predict_match_v2(paket, h_code, a_code, h_out_names=None, a_out_names=None,
                     vegas_sp=None, vegas_ou=None, game_us_date=None, fresh_mode=False):
    teams = paket["teams"]
    players = paket["players"]
    ht, at = teams.get(h_code), teams.get(a_code)
    if not ht or not at:
        return None

    if not game_us_date:
        game_us_date = (datetime.utcnow() - timedelta(hours=5)).strftime("%Y-%m-%d")

    h_rest, h_b2b, h_3in4 = calc_fatigue(ht, game_us_date)
    a_rest, a_b2b, a_3in4 = calc_fatigue(at, game_us_date)

    h_off_d, h_def_d, h_matched = calc_smart_injury_impact(players.get(h_code, []), h_out_names, fresh_mode)
    a_off_d, a_def_d, a_matched = calc_smart_injury_impact(players.get(a_code, []), a_out_names, fresh_mode)

    # Çekirdek V6+V8 Hibrit Motor
    exp_pace = (ht["pace"] + at["pace"]) / 2.0
    h_eff = (ht["off"] + at["def"]) / 2.0
    a_eff = (at["off"] + ht["def"]) / 2.0

    h_base = (exp_pace * h_eff / 100.0) * 0.55 + ((ht["pts"] + at["opp"]) / 2.0) * 0.45
    a_base = (exp_pace * a_eff / 100.0) * 0.55 + ((at["pts"] + ht["opp"]) / 2.0) * 0.45

    # Elo + Ev Sahibi + Yorgunluk (B2B + 3-in-4)
    elo_margin = ((ht["elo"] - at["elo"]) / 25.0) + 2.3
    venue_margin = (ht["home_m"] - at["away_m"]) * 0.16
    raw_margin = (h_base - a_base) * 0.45 + elo_margin * 0.40 + venue_margin * 0.15

    fat_h = h_b2b * 1.7 + h_3in4 * 0.9
    fat_a = a_b2b * 1.7 + a_3in4 * 0.9
    fat_adj = fat_a - fat_h
    # İki takım da yorgunsa maç temposu düşer!
    tot_fat_pen = (h_b2b + a_b2b) * 1.3 + (h_3in4 + a_3in4) * 0.7

    base_tot = (h_base + a_base) - tot_fat_pen
    h_score = (base_tot / 2.0) + ((raw_margin + fat_adj) / 2.0) - h_off_d + a_def_d
    a_score = (base_tot / 2.0) - ((raw_margin + fat_adj) / 2.0) - a_off_d + h_def_d

    tot = h_score + a_score
    margin = h_score - a_score

    # Bayesyen Piyasa Çapalı Toplam & Fark (Gerçekçi Olasılık Hesabı İçin!)
    if vegas_ou is not None:
        # Ham model %45 + Vegas %55 + Taze sakatlık şoku tam etki
        cal_tot = 0.45 * tot + 0.55 * vegas_ou + (-(h_off_d + a_off_d) + (h_def_d + a_def_d)) * (0.45 if fresh_mode else 0.0)
    else:
        cal_tot = tot

    if vegas_sp is not None:
        v_margin = -vegas_sp
        cal_margin = 0.45 * margin + 0.55 * v_margin + (-(h_off_d - a_off_d) + (a_def_d - h_def_d)) * (0.45 if fresh_mode else 0.0)
    else:
        cal_margin = margin

    # Çeyrek ve 1. Yarı DNA'sı (V8 Bench + Çeyrek Dengesi)
    q1 = (ht["q1"] + at["oq1"] + at["q1"] + ht["oq1"]) / 2.0
    q2 = (ht["q2"] + at["oq2"] + at["q2"] + ht["oq2"]) / 2.0
    q3 = (ht["q3"] + at["oq3"] + at["q3"] + ht["oq3"]) / 2.0
    q4 = (ht["q4"] + at["oq4"] + at["q4"] + ht["oq4"]) / 2.0
    q_sum = q1 + q2 + q3 + q4
    if q_sum > 0:
        # Çeyrekleri kalibre toplama oturt (sahte çöküşleri engeller!)
        sc = cal_tot / q_sum
        q1, q2, q3, q4 = q1 * sc, q2 * sc, q3 * sc, q4 * sc
    h1_tot = q1 + q2

    # Olasılıklar (Bayesyen kalibre tahmin üzerinden — aşırı özgüven yok!)
    p_hw = norm_cdf(cal_margin / 13.2)
    p_aw = 1.0 - p_hw
    p_11 = norm_cdf(cal_margin / 13.2) * norm_cdf((cal_margin * 0.52) / 9.2)
    p_22 = norm_cdf(-cal_margin / 13.2) * norm_cdf((-cal_margin * 0.52) / 9.2)

    # ==========================================================
    # KESKİN NİŞANCI SİNYAL MOTORU (TATLI BÖLGE KURALLARI)
    # ==========================================================
    signals = []
    top_picks = []  # Günün Vitrini için (score, label, detail)

    if vegas_sp is not None:
        v_fav = -vegas_sp
        # 1) SÜPER FAVORİ İY/MS (Model + Vegas hemfikir!)
        if margin >= 7.0 and v_fav >= 6.0:
            signals.append(("green", f"🔥 <b>SÜPER FAVORİ İY/MS (1/1): {h_code}</b> | 2 sezonda %69.1 tuttu! (Oran <b>1.48+</b> ise DEĞERLİ)"))
            top_picks.append((95, f"{h_code}-{a_code}", f"🔥 Süper Favori İY/MS (1/1) — {h_code} (Oran 1.48+ ara)"))
        elif margin <= -7.0 and v_fav <= -6.0:
            signals.append(("green", f"🔥 <b>SÜPER FAVORİ İY/MS (2/2): {a_code}</b> | 2 sezonda %69.1 tuttu! (Oran <b>1.48+</b> ise DEĞERLİ)"))
            top_picks.append((95, f"{h_code}-{a_code}", f"🔥 Süper Favori İY/MS (2/2) — {a_code} (Oran 1.48+ ara)"))

        # 2) HANDİKAP TATLI BÖLGE (3.5 - 7.5 sayı) vs AŞIRI SAPMA (8+)
        edge_sp = margin + vegas_sp
        abs_sp = abs(edge_sp)
        side_txt = f"{h_code} ({vegas_sp:+.1f})" if edge_sp > 0 else f"{a_code} ({-vegas_sp:+.1f})"
        if 3.5 <= abs_sp <= 7.5:
            signals.append(("green", f"🎯 <b>TATLI BÖLGE HANDİKAP: {side_txt}</b> | Piyasadan <b>{abs_sp:.1f} sayı</b> fark! (Altın aralık)"))
            top_picks.append((88 + abs_sp, f"{h_code}-{a_code}", f"🎯 Handikap {side_txt} (Fark: {abs_sp:.1f} sayı)"))
        elif abs_sp > 7.5:
            signals.append(("gold", f"⚠️ <b>AŞIRI HANDİKAP SAPMASI ({abs_sp:.1f} sy):</b> {side_txt} — 2. Sekmede sakatlıkları manuel kontrol et!"))

    if vegas_ou is not None:
        ou_diff = tot - vegas_ou
        # 3) ALT / ÜST TATLI BÖLGE (3.5 - 7.5 sayı) vs AŞIRI SAPMA (8+)
        if -7.5 <= ou_diff <= -3.5:
            signals.append(("green", f"🎯 <b>TATLI BÖLGE ALT ({vegas_ou} ALT):</b> Model <b>{abs(ou_diff):.1f} sayı</b> düşük ({tot:.1f})"))
            top_picks.append((85 + abs(ou_diff), f"{h_code}-{a_code}", f"🎯 Maç {vegas_ou} ALT (Fark: -{abs(ou_diff):.1f} sy)"))
        elif 4.0 <= ou_diff <= 7.5:
            signals.append(("green", f"🎯 <b>TATLI BÖLGE ÜST ({vegas_ou} ÜST):</b> Model <b>+{ou_diff:.1f} sayı</b> yüksek ({tot:.1f})"))
            top_picks.append((82 + ou_diff, f"{h_code}-{a_code}", f"🎯 Maç {vegas_ou} ÜST (Fark: +{ou_diff:.1f} sy)"))
        elif abs(ou_diff) > 7.5:
            yon = "ALT" if ou_diff < 0 else "ÜST"
            signals.append(("gold", f"⚠️ <b>AŞIRI TOPLAM SAPMASI ({ou_diff:+.1f} sy -> {yon}):</b> 2. Sekmede taze sakatları doğrulamadan oynama!"))

        # 4) 2. ÇEYREK BENCH DNA (1.8 - 3.8 sayı tatlı aralık!)
        syn_q2 = vegas_ou * 0.249
        q2_d = q2 - syn_q2
        if -4.0 <= q2_d <= -1.7:
            signals.append(("green", f"🔥 <b>2. ÇEYREK ALT:</b> Tahmin {q2:.1f} (Piyasa ~{syn_q2:.1f}) | 2 sezonda %57.3!"))
            top_picks.append((86, f"{h_code}-{a_code}", f"🔥 2. Çeyrek ALT (Tahmin {q2:.1f} vs ~{syn_q2:.1f})"))
        elif 1.8 <= q2_d <= 4.0:
            signals.append(("blue", f"✅ <b>2. ÇEYREK ÜST:</b> Tahmin {q2:.1f} (Piyasa ~{syn_q2:.1f}) | 2 sezonda %54.4!"))

        # 5) 3. ÇEYREK İDDAA BAREM KONTROLÜ
        if q3 >= 57.2:
            signals.append(("blue", f"⏱️ <b>3. ÇEYREK İDDAA KONTROLÜ:</b> Tahmin {q3:.1f} sy! İddaa 3.Ç'yi 1.Ç/2.Ç'den düşük açtıysa ÜST kovala."))

    return {
        "h_score": round(h_score, 1), "a_score": round(a_score, 1),
        "tot": round(tot, 1), "cal_tot": round(cal_tot, 1),
        "margin": round(margin, 1), "cal_margin": round(cal_margin, 1),
        "h1_tot": round(h1_tot, 1),
        "q1": round(q1, 1), "q2": round(q2, 1), "q3": round(q3, 1), "q4": round(q4, 1),
        "p_hw": p_hw, "p_aw": p_aw, "p_11": p_11, "p_22": p_22,
        "h_b2b": h_b2b, "a_b2b": a_b2b, "h_3in4": h_3in4, "a_3in4": a_3in4,
        "h_elo": ht["elo"], "a_elo": at["elo"],
        "h_off_d": h_off_d, "a_off_d": a_off_d, "h_def_d": h_def_d, "a_def_d": a_def_d,
        "signals": signals, "top_picks": top_picks
    }

# ==========================================================
# 4) SANAL KASA VE OTOMATİK SONUÇLANDIRMA (TEKLİ + KOMBİNE!)
# ==========================================================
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

def get_current_bankrolls(kasa):
    k_id = float(kasa.get("baslangic", 10000.0))
    k_gl = float(kasa.get("baslangic", 10000.0))
    for b in kasa.get("bahisler", []):
        if b["durum"] == "Kazandı":
            k_id += b["tutar"] * (b["iddaa_o"] - 1.0)
            k_gl += b["tutar"] * (b["global_o"] - 1.0)
        elif b["durum"] == "Kaybetti":
            k_id -= b["tutar"]
            k_gl -= b["tutar"]
    return k_id, k_gl

def eval_single_leg(event_id, pazar, barem, res_map):
    if event_id not in res_map:
        return "Bekliyor"
    r = res_map[event_id]
    br = float(barem or 0.0)
    if pazar == "Maç Sonucu 1 (Ev)": return "Kazandı" if r["h_pts"] > r["a_pts"] else "Kaybetti"
    if pazar == "Maç Sonucu 2 (Dep)": return "Kazandı" if r["a_pts"] > r["h_pts"] else "Kaybetti"
    if pazar == "Süper Favori İY/MS (1/1)": return "Kazandı" if (r["h_1h"] > r["a_1h"] and r["h_pts"] > r["a_pts"]) else "Kaybetti"
    if pazar == "Süper Favori İY/MS (2/2)": return "Kazandı" if (r["a_1h"] > r["h_1h"] and r["a_pts"] > r["h_pts"]) else "Kaybetti"
    if pazar == "Maç Toplam ÜST":
        t = r["h_pts"] + r["a_pts"]
        return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "Maç Toplam ALT":
        t = r["h_pts"] + r["a_pts"]
        return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "1. Yarı ÜST":
        t = r["h_1h"] + r["a_1h"]
        return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "1. Yarı ALT":
        t = r["h_1h"] + r["a_1h"]
        return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "2. Çeyrek ALT": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] < br else "Kaybetti")
    if pazar == "2. Çeyrek ÜST": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ÜST": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ALT": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] < br else "Kaybetti")
    if pazar == "Handikap Ev":
        d = r["h_pts"] + br - r["a_pts"]
        return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    if pazar == "Handikap Dep":
        d = r["a_pts"] + br - r["h_pts"]
        return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    return "Bekliyor"

# ==========================================================
# ANA ARAYÜZ
# ==========================================================
paket, synced_cnt = load_and_sync_paket()
kasa = load_kasa()
k_id_now, k_gl_now = get_current_bankrolls(kasa)

st.markdown("## 🏀 NBA Pro Radar `V2 PRO`")
if not paket:
    st.error("⚠️ `uygulama_verisi.json` bulunamadı! GitHub deposunu kontrol et.")
    st.stop()

sync_txt = f" (+{synced_cnt} yeni maç canlı eklendi ✅)" if synced_cnt > 0 else " (Güncel ✅)"
st.caption(f"Keskin Nişancı Motoru | {paket['total_games']:,} Maç | Son Tarih: {paket['updated_at']}{sync_txt}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📡 Günün Radarı",
    "🧪 Oran & Kelly",
    "🎫 Kupon (2-6'lı)",
    "💰 Sanal Kasa"
])

games = fetch_upcoming_games()

# ==========================================================
# SEKME 1: GÜNÜN RADARI + EN KESKİN FIRSATLAR VİTRİNİ
# ==========================================================
with tab1:
    if not games:
        st.info("Şu an yaklaşan NBA maçı görünmüyor. Maç günleri yeni bülten otomatik düşer.")
    else:
        # Önce tüm maçları analiz et ki en üste VİTRİN çıkarabilelim!
        analyzed = []
        all_top_picks = []
        for g in games:
            inj = fetch_game_injuries(g["id"])
            h_outs = [x["name"] for x in inj.get(g["home"], []) if x["is_out"]]
            a_outs = [x["name"] for x in inj.get(g["away"], []) if x["is_out"]]
            pr = predict_match_v2(
                paket, g["home"], g["away"], h_outs, a_outs,
                g["vegas_sp"], g["vegas_ou"], g["us_date"], fresh_mode=False
            )
            if pr:
                analyzed.append((g, inj, pr))
                all_top_picks.extend(pr["top_picks"])

        # GÜNÜN EN KESKİN FIRSATLARI VİTRİNİ
        all_top_picks.sort(key=lambda x: x[0], reverse=True)
        if all_top_picks:
            st.markdown("<div class='hero-box'><b>🎯 GÜNÜN KESKİN NİŞANCI VİTRİNİ (Sadece Tatlı Bölge)</b>", unsafe_allow_html=True)
            for _, mac_lbl, pick_txt in all_top_picks[:4]:
                st.markdown(f"• **{mac_lbl}:** {pick_txt}")
            st.caption("💡 Kural: Aşağıdan maçı incele, 2. Sekmede gerçek oranı girip 100 TL'ye 103+ TL veriyorsa oyna.")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("🎯 Bugün Tatlı Bölgeye giren net bir fırsat yok — **hiç oynamamak da kâr etmektir!**")

        sadece_sinyal = st.toggle("🔍 Sadece Sinyalli Maçları Göster", value=False)

        for g, inj, pr in analyzed:
            if sadece_sinyal and not pr["signals"]:
                continue
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {g['home']} vs {g['away']}")
                c2.caption(f"🕒 {g['time_tr']}")

                # Yorgunluk & Elo Şeridi
                tags = [f"Elo: {pr['h_elo']:.0f} vs {pr['a_elo']:.0f}"]
                if pr["h_b2b"]: tags.append(f"⚠️ **{g['home']} B2B**")
                if pr["a_b2b"]: tags.append(f"⚠️ **{g['away']} B2B**")
                if pr["h_3in4"]: tags.append(f"😴 {g['home']} 3g/4m")
                if pr["a_3in4"]: tags.append(f"😴 {g['away']} 3g/4m")
                st.caption(" | ".join(tags))

                m1, m2, m3 = st.columns(3)
                m1.metric("Ham Skor", f"{pr['h_score']:.0f} - {pr['a_score']:.0f}")
                ou_delta = f"Vegas: {g['vegas_ou']}" if g["vegas_ou"] else "Barem yok"
                m2.metric("Toplam / Kalibre", f"{pr['tot']:.1f} / {pr['cal_tot']:.1f}", ou_delta)
                m3.metric("Kazanma %", f"%{pr['p_hw']*100:.0f} / %{pr['p_aw']*100:.0f}", g["vegas_det"] or "-")

                st.caption(f"⏱️ **1Y:** {pr['h1_tot']:.1f} | **Çeyrekler:** 1Ç:{pr['q1']:.1f} • 2Ç:{pr['q2']:.1f} • 3Ç:{pr['q3']:.1f} • 4Ç:{pr['q4']:.1f}")
                if g["h_ml"] and g["a_ml"]:
                    st.caption(f"🌍 Global MS: {g['home']} `{g['h_ml']:.2f}` | {g['away']} `{g['a_ml']:.2f}`")

                if inj.get(g["home"]):
                    st.caption(f"🏥 {g['home']}: " + ", ".join(f"{x['name']}({x['tag']})" for x in inj[g["home"]][:4]))
                if inj.get(g["away"]):
                    st.caption(f"🏥 {g['away']}: " + ", ".join(f"{x['name']}({x['tag']})" for x in inj[g["away"]][:4]))

                if pr["signals"]:
                    for sev, msg in pr["signals"]:
                        st.markdown(f"<div class='sig-{sev}'>{msg}</div>", unsafe_allow_html=True)
                else:
                    st.caption("➖ Piyasa dengeli — uzak dur (PAS).")

# ==========================================================
# SEKME 2: SAKATLIK & GERÇEK ORAN (+EV & ÇEYREK KELLY)
# ==========================================================
with tab2:
    st.markdown("### 🧪 Sakatlık Laboratuvarı & Çeyrek Kelly Ölçer")
    if games:
        g_labels = [f"{g['home']} vs {g['away']} ({g['time_tr']})" for g in games]
        sel_idx = st.selectbox("Maç Seç:", range(len(games)), format_func=lambda i: g_labels[i])
        sg = games[sel_idx]
        h_code, a_code = sg["home"], sg["away"]
        inj = fetch_game_injuries(sg["id"])
        def_h_out = [x["name"] for x in inj.get(h_code, []) if x["is_out"]]
        def_a_out = [x["name"] for x in inj.get(a_code, []) if x["is_out"]]
        v_sp, v_ou, ev_id, us_d = sg["vegas_sp"], sg["vegas_ou"], sg["id"], sg["us_date"]
        gl_h_ml, gl_a_ml = sg["h_ml"], sg["a_ml"]
    else:
        t_list = sorted(paket["teams"].keys())
        c1, c2 = st.columns(2)
        h_code = c1.selectbox("Ev Sahibi", t_list, index=0)
        a_code = c2.selectbox("Deplasman", t_list, index=1)
        def_h_out, def_a_out, v_sp, v_ou, ev_id, us_d = [], [], None, None, "manual", None
        gl_h_ml, gl_a_ml = None, None

    # Taze Sakatlık Seçimi (Eski sakatları çifte kesmemek için açık açıklama!)
    taze_mod = st.toggle("⚡ Sadece BUGÜN / YENİ Sakatlananları Hesapla (Tam Etki)", value=True,
                         help="Açıkken seçtiğin oyunculara tam taze sakatlık ağırlığı uygulanır. Haftalardır sakat olanları listeden çıkar!")

    h_pdict = {f"{p['name']} ({p['pts']}sy)": p["name"] for p in paket["players"].get(h_code, [])}
    a_pdict = {f"{p['name']} ({p['pts']}sy)": p["name"] for p in paket["players"].get(a_code, [])}
    h_def = [lbl for lbl, nm in h_pdict.items() if any(d.lower() in nm.lower() or nm.lower() in d.lower() for d in def_h_out)]
    a_def = [lbl for lbl, nm in a_pdict.items() if any(d.lower() in nm.lower() or nm.lower() in d.lower() for d in def_a_out)]

    c_h, c_a = st.columns(2)
    h_sel_lbls = c_h.multiselect(f"🏥 {h_code} Eksikler (Eskileri sil)", list(h_pdict.keys()), default=h_def)
    a_sel_lbls = c_a.multiselect(f"🏥 {a_code} Eksikler (Eskileri sil)", list(a_pdict.keys()), default=a_def)

    h_out_sel = [h_pdict[x] for x in h_sel_lbls]
    a_out_sel = [a_pdict[x] for x in a_sel_lbls]

    pr = predict_match_v2(paket, h_code, a_code, h_out_sel, a_out_sel, v_sp, v_ou, us_d, fresh_mode=taze_mod)
    if pr:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{h_code} - {a_code}", f"{pr['h_score']:.1f} - {pr['a_score']:.1f}")
        m2.metric("Ham / Kalibre Top", f"{pr['tot']:.1f} / {pr['cal_tot']:.1f}")
        m3.metric("Akıllı Sakatlık", f"-{pr['h_off_d']:.1f} / -{pr['a_off_d']:.1f} sy")

        st.divider()
        st.markdown("### 🎯 Gerçek Oran Kontrolü (+EV & Çeyrek Kelly)")
        pazar = st.selectbox("Bahis Dalı Seç:", [
            "Süper Favori İY/MS (1/1)", "Süper Favori İY/MS (2/2)",
            "Maç Toplam ALT", "Maç Toplam ÜST",
            "Handikap Ev", "Handikap Dep",
            "2. Çeyrek ALT", "2. Çeyrek ÜST",
            "3. Çeyrek ÜST", "3. Çeyrek ALT",
            "1. Yarı ÜST", "1. Yarı ALT",
            "Maç Sonucu 1 (Ev)", "Maç Sonucu 2 (Dep)"
        ])

        col_b, col_o, col_g = st.columns(3)
        barem = 0.0
        if any(k in pazar for k in ("ÜST", "ALT", "Handikap")):
            if "Maç Toplam" in pazar: def_b = v_ou or pr["cal_tot"]
            elif "1. Yarı" in pazar:  def_b = pr["h1_tot"]
            elif "2. Çeyrek" in pazar: def_b = pr["q2"]
            elif "3. Çeyrek" in pazar: def_b = pr["q3"]
            elif pazar == "Handikap Ev":  def_b = v_sp if v_sp is not None else -round(pr["cal_margin"] * 2) / 2
            else:                         def_b = -v_sp if v_sp is not None else round(pr["cal_margin"] * 2) / 2
            barem = col_b.number_input("Barem (+ veya -):", value=float(round(def_b * 2) / 2), step=0.5)
        else:
            col_b.caption("Barem: Gerekmiyor")

        def_gl = 1.90
        if pazar == "Maç Sonucu 1 (Ev)" and gl_h_ml: def_gl = gl_h_ml
        elif pazar == "Maç Sonucu 2 (Dep)" and gl_a_ml: def_gl = gl_a_ml

        iddaa_o  = col_o.number_input("İddaa Oranı:", min_value=1.01, max_value=25.0, value=1.65, step=0.02)
        global_o = col_g.number_input("Global Oran:", min_value=1.01, max_value=25.0, value=float(def_gl), step=0.02)

        # DÜZELTİLMİŞ VE KALİBRE OLASILIK HESABI
        if pazar == "Süper Favori İY/MS (1/1)": prob = pr["p_11"]
        elif pazar == "Süper Favori İY/MS (2/2)": prob = pr["p_22"]
        elif pazar == "Maç Sonucu 1 (Ev)": prob = pr["p_hw"]
        elif pazar == "Maç Sonucu 2 (Dep)": prob = pr["p_aw"]
        elif pazar == "Maç Toplam ÜST": prob = 1.0 - norm_cdf((barem - pr["cal_tot"]) / 17.5)
        elif pazar == "Maç Toplam ALT": prob = norm_cdf((barem - pr["cal_tot"]) / 17.5)
        elif pazar == "1. Yarı ÜST": prob = 1.0 - norm_cdf((barem - pr["h1_tot"]) / 11.6)
        elif pazar == "1. Yarı ALT": prob = norm_cdf((barem - pr["h1_tot"]) / 11.6)
        elif pazar == "2. Çeyrek ALT": prob = norm_cdf((barem - pr["q2"]) / 8.0)
        elif pazar == "2. Çeyrek ÜST": prob = 1.0 - norm_cdf((barem - pr["q2"]) / 8.0)
        elif pazar == "3. Çeyrek ÜST": prob = 1.0 - norm_cdf((barem - pr["q3"]) / 8.0)
        elif pazar == "3. Çeyrek ALT": prob = norm_cdf((barem - pr["q3"]) / 8.0)
        elif pazar == "Handikap Ev":  prob = 1.0 - norm_cdf((-barem - pr["cal_margin"]) / 13.2)
        else:                         prob = norm_cdf((barem - pr["cal_margin"]) / 13.2)  # Handikap Dep: a_pts + barem > h_pts

        donus_id = prob * iddaa_o * 100.0
        donus_gl = prob * global_o * 100.0
        adil_o   = round(1.0 / max(0.05, prob), 2)
        kelly_id = quarter_kelly_stake(prob, iddaa_o, k_id_now)
        kelly_gl = quarter_kelly_stake(prob, global_o, k_gl_now)

        best_d = max(donus_id, donus_gl)
        css = "sig-green" if best_d >= 103 else ("sig-gold" if best_d >= 98 else "sig-red")
        baslik = "🟢 DEĞERLİ FIRSAT!" if best_d >= 103 else ("🟡 SINIRDA (DİKKAT)" if best_d >= 98 else "🔴 KASA TUZAĞI (PAS GEÇ)")
        st.markdown(
            f"<div class='{css}'><b>{baslik}</b> | Model İhtimali: <b>%{prob*100:.1f}</b> (Adil Oran: <b>{adil_o}</b>)<br>"
            f"🇹🇷 İddaa ({iddaa_o:.2f}) -> 100 TL'ye <b>{donus_id:.1f} TL</b> | Kelly Önerisi: <b>{kelly_id:.0f} TL</b><br>"
            f"🌍 Global ({global_o:.2f}) -> 100 TL'ye <b>{donus_gl:.1f} TL</b> | Kelly Önerisi: <b>{kelly_gl:.0f} TL</b></div>",
            unsafe_allow_html=True
        )

        # Kayıt Tutarı (Varsayılan Kelly önerisi veya 150 TL)
        def_stake = int(kelly_gl if kelly_gl >= 50 else (kelly_id if kelly_id >= 50 else 150))
        stake_tek = st.number_input("Sanal Kasa Tutarı (TL):", min_value=20, max_value=5000, value=def_stake, step=10)

        b1, b2 = st.columns(2)
        if b1.button("🎫 Kupona Ekle (3. Sekme)", use_container_width=True):
            st.session_state.kupon_ayaklar.append({
                "event_id": ev_id, "mac": f"{h_code}-{a_code}",
                "pazar": pazar, "barem": barem,
                "iddaa_o": iddaa_o, "global_o": global_o, "prob": round(prob, 4)
            })
            st.success("Kupona eklendi! 3. Sekmeye geçip kontrol edebilirsin.")

        if b2.button(f"💰 Tekli Sanal Kasa ({stake_tek} TL)", use_container_width=True):
            kasa["bahisler"].append({
                "tarih": (datetime.utcnow() + timedelta(hours=3)).strftime("%d.%m %H:%M"),
                "tip": "Tekli", "dal": pazar,
                "detay": f"{h_code}-{a_code} | {pazar} ({barem if barem else '-'})",
                "event_id": ev_id, "barem": barem,
                "ayaklar": [{"event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar, "barem": barem}],
                "iddaa_o": iddaa_o, "global_o": global_o,
                "tutar": float(stake_tek), "durum": "Bekliyor"
            })
            save_kasa(kasa)
            st.success("Sanal Kasaya kaydedildi! (4. Sekmeden takip et)")

# ==========================================================
# SEKME 3: 2'Lİ - 6'LI MANTIKLI KUPON LABORATUVARI
# ==========================================================
with tab3:
    st.markdown("### 🎫 Mantıklı Kupon Laboratuvarı (2'li – 6'lı)")
    ayaklar = st.session_state.kupon_ayaklar
    if not ayaklar:
        st.info("Kuponun boş. **2. Sekmeden** maç seçip 'Kupona Ekle' butonuna bas.")
    else:
        top_o_id, top_o_gl, top_prob = 1.0, 1.0, 1.0
        tuzak_var = False
        mac_set = []
        for i, a in enumerate(ayaklar):
            ev_gl = a["prob"] * a["global_o"] * 100
            ev_id = a["prob"] * a["iddaa_o"] * 100
            top_o_id *= a["iddaa_o"]
            top_o_gl *= a["global_o"]
            top_prob *= a["prob"]
            mac_set.append(a["mac"])
            if max(ev_gl, ev_id) < 98:
                tuzak_var = True
            ikon_a = "🟢" if max(ev_gl, ev_id) >= 103 else ("🟡" if max(ev_gl, ev_id) >= 98 else "🔴")
            c1, c2 = st.columns([5, 1])
            c1.write(f"{ikon_a} **{i+1}. {a['mac']}** — {a['pazar']} ({a['barem'] if a['barem'] else '-'}) | İd:`{a['iddaa_o']:.2f}` Gl:`{a['global_o']:.2f}` | `%{a['prob']*100:.0f}`")
            if c2.button("🗑️", key=f"del_{i}"):
                ayaklar.pop(i)
                st.rerun()

        st.divider()
        bek_id = top_prob * top_o_id * 100
        bek_gl = top_prob * top_o_gl * 100
        kelly_k = quarter_kelly_stake(top_prob, top_o_gl, k_gl_now, max_pct=0.025)

        m1, m2, m3 = st.columns(3)
        m1.metric("İddaa / Global Oran", f"{top_o_id:.2f} / {top_o_gl:.2f}")
        m2.metric("Tutma Şansı", f"%{top_prob*100:.1f}")
        m3.metric("100 TL Dönüş (İd/Gl)", f"{bek_id:.0f} / {bek_gl:.0f} TL")

        # Akıllı Kupon Uyarıları
        if len(mac_set) != len(set(mac_set)):
            st.warning("⚠️ Aynı maçtan 2 seçim ekledin! Korelasyon nedeniyle gerçek olasılık çarpımdan farklı olabilir.")
        if tuzak_var:
            st.error("🚫 Kuponda tek başına zararlı (🔴) bir ayak var! Zararlı ayak bütün kombinenin matematiğini bozar.")
        if len(ayaklar) >= 4:
            st.warning("⚠️ 4+ maçlık kombinelerde kasa komisyonu katlanır. En sağlıklı kombine 2'li veya 3'lüdür.")

        def_k_tutar = int(kelly_k if kelly_k >= 30 else 100)
        tutar = st.number_input(f"Sanal Kupon Tutarı (Kelly Önerisi: {kelly_k:.0f} TL):", min_value=20, max_value=3000, value=def_k_tutar, step=10)
        c_k1, c_k2 = st.columns(2)
        if c_k1.button("💾 Kuponu Sanal Kasaya Kaydet", use_container_width=True):
            ozet = " + ".join(f"{x['mac']}({x['pazar']})" for x in ayaklar)
            kasa["bahisler"].append({
                "tarih": (datetime.utcnow() + timedelta(hours=3)).strftime("%d.%m %H:%M"),
                "tip": f"{len(ayaklar)}'li Kombine",
                "dal": f"{len(ayaklar)}'li Kombine",
                "detay": ozet,
                "event_id": "kombine", "barem": 0,
                "ayaklar": copy.deepcopy(ayaklar),
                "iddaa_o": round(top_o_id, 2), "global_o": round(top_o_gl, 2),
                "tutar": float(tutar), "durum": "Bekliyor"
            })
            save_kasa(kasa)
            st.session_state.kupon_ayaklar = []
            st.success("Kupon Sanal Kasaya kaydedildi! Yarın sabah tek tıkla otomatik kontrol edilecek.")
            st.rerun()
        if c_k2.button("🧹 Kuponu Temizle", use_container_width=True):
            st.session_state.kupon_ayaklar = []
            st.rerun()

# ==========================================================
# SEKME 4: 1 AYLIK SANAL KASA + GRAFİK + ORAN BANDI RÖNTGENİ
# ==========================================================
with tab4:
    st.markdown("### 💰 1 Aylık Sanal Kasa & Kâr Röntgeni")
    bahisler = kasa["bahisler"]

    if st.button("🔄 Dün Geceyi ESPN'den Otomatik Kontrol Et (Tekli + Kombine)", use_container_width=True):
        res_map = fetch_recent_results()
        guncel = 0
        for b in bahisler:
            if b["durum"] != "Bekliyor":
                continue
            legs = b.get("ayaklar")
            if not legs and b.get("event_id") and b.get("event_id") != "kombine":
                legs = [{"event_id": b["event_id"], "pazar": b["dal"], "barem": b.get("barem", 0)}]
            if not legs:
                continue

            sonuclar = [eval_single_leg(lg["event_id"], lg["pazar"], lg.get("barem", 0), res_map) for lg in legs]
            if "Kaybetti" in sonuclar:
                b["durum"] = "Kaybetti"
                guncel += 1
            elif "Bekliyor" not in sonuclar:
                if all(s == "İade" for s in sonuclar):
                    b["durum"] = "İade"
                else:
                    b["durum"] = "Kazandı"
                guncel += 1
        save_kasa(kasa)
        st.success(f"{guncel} kupon otomatik sonuçlandırıldı!")
        st.rerun()

    k_id, k_gl = get_current_bankrolls(kasa)
    biten = [b for b in bahisler if b["durum"] in ("Kazandı", "Kaybetti")]
    toplam_yat = sum(b["tutar"] for b in biten)
    roi_id = ((k_id - kasa["baslangic"]) / toplam_yat * 100) if toplam_yat > 0 else 0.0
    roi_gl = ((k_gl - kasa["baslangic"]) / toplam_yat * 100) if toplam_yat > 0 else 0.0
    kazanan = sum(1 for b in biten if b["durum"] == "Kazandı")

    m1, m2, m3 = st.columns(3)
    m1.metric("🇹🇷 İddaa Kasa", f"{k_id:,.0f} TL", f"{k_id - kasa['baslangic']:+,.0f} TL (ROI:%{roi_id:+.1f})")
    m2.metric("🌍 Global Kasa", f"{k_gl:,.0f} TL", f"{k_gl - kasa['baslangic']:+,.0f} TL (ROI:%{roi_gl:+.1f})")
    m3.metric("Tutan / Biten", f"{kazanan} / {len(biten)}", f"%{kazanan/len(biten)*100:.0f}" if biten else "-")

    # Kasa Büyüme Grafiği + Çift Röntgen (Dal Bazlı & Oran Bandı)
    if biten:
        st.markdown("#### 📈 Sanal Kasa Büyüme Grafiği")
        hist_id, hist_gl = [kasa["baslangic"]], [kasa["baslangic"]]
        ci, cg = kasa["baslangic"], kasa["baslangic"]
        for b in biten:
            if b["durum"] == "Kazandı":
                ci += b["tutar"] * (b["iddaa_o"] - 1.0)
                cg += b["tutar"] * (b["global_o"] - 1.0)
            else:
                ci -= b["tutar"]
                cg -= b["tutar"]
            hist_id.append(ci)
            hist_gl.append(cg)
        chart_df = pd.DataFrame({"İddaa Kasa (TL)": hist_id, "Global Kasa (TL)": hist_gl})
        st.line_chart(chart_df)

        df_b = pd.DataFrame(biten)
        df_b["kar_id"] = np.where(df_b["durum"]=="Kazandı", df_b["tutar"]*(df_b["iddaa_o"]-1), -df_b["tutar"])
        df_b["kar_gl"] = np.where(df_b["durum"]=="Kazandı", df_b["tutar"]*(df_b["global_o"]-1), -df_b["tutar"])

        st.markdown("#### 📊 Hangi Bahis Dalı Para Kazandırıyor?")
        ozet_dal = df_b.groupby("dal").agg(
            Adet=("durum", "count"),
            İddaa_TL=("kar_id", "sum"),
            Global_TL=("kar_gl", "sum")
        ).reset_index()
        st.dataframe(ozet_dal, use_container_width=True, hide_index=True)

        st.markdown("#### 🎯 Hangi Oran Bandı Para Kazandırıyor? (Global Bazlı)")
        bins = [1.0, 1.50, 1.85, 2.30, 50.0]
        lbls = ["1.01 - 1.50", "1.50 - 1.85", "1.85 - 2.30", "2.30+"]
        df_b["oran_bandi"] = pd.cut(df_b["global_o"], bins=bins, labels=lbls)
        ozet_oran = df_b.groupby("oran_bandi", observed=True).agg(
            Adet=("durum", "count"),
            İddaa_TL=("kar_id", "sum"),
            Global_TL=("kar_gl", "sum")
        ).reset_index()
        st.dataframe(ozet_oran, use_container_width=True, hide_index=True)

    st.markdown("#### 📝 Kayıtlı Kuponlar")
    if not bahisler:
        st.info("Henüz kupon yok. 2. veya 3. Sekmeden ilk V2 kuponunu ekle!")
    else:
        for i in range(len(bahisler)-1, -1, -1):
            b = bahisler[i]
            ikon = "⏳" if b["durum"]=="Bekliyor" else ("✅" if b["durum"]=="Kazandı" else ("🔁" if b["durum"]=="İade" else "❌"))
            with st.container(border=True):
                st.write(f"{ikon} **{b['tarih']}** | {b['detay']}")
                st.caption(f"Tutar: {b['tutar']:.0f} TL | İddaa:`{b['iddaa_o']:.2f}` | Global:`{b['global_o']:.2f}` | **{b['durum']}**")
                if b["durum"] == "Bekliyor":
                    c1, c2, c3 = st.columns(3)
                    if c1.button("✅ Kazandı", key=f"w_{i}"):
                        b["durum"] = "Kazandı"; save_kasa(kasa); st.rerun()
                    if c2.button("❌ Kaybetti", key=f"l_{i}"):
                        b["durum"] = "Kaybetti"; save_kasa(kasa); st.rerun()
                    if c3.button("🗑️ Sil", key=f"x_{i}"):
                        bahisler.pop(i); save_kasa(kasa); st.rerun()

    st.divider()
    st.caption("💡 Önemli: Streamlit 1 gün kullanılmayınca uykuya geçebilir; her akşam kuponlarını girdikten sonra 1 tıkla yedeğini telefonuna indir!")
    st.download_button("📥 Sanal Kasa Yedeğini İndir", data=json.dumps(kasa, ensure_ascii=False, indent=2),
                       file_name="sanal_kasa_yedek.json", use_container_width=True)
    yukle = st.file_uploader("📤 Eski Yedeği Geri Yükle", type=["json"])
    if yukle is not None:
        try:
            save_kasa(json.load(yukle))
            st.success("Yedek geri yüklendi!")
            st.rerun()
        except Exception:
            st.error("Dosya okunamadı.")
