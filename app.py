import os, json, math, copy, re, random, unicodedata, requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

st.set_page_config(
    page_title="NBA Pro Radar V3.2 +EV",
    page_icon="🏀",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.block-container {padding-top: 0.85rem; padding-bottom: 3.5rem; max-width: 760px;}
.stMetric {background-color: #161b22; padding: 10px 12px; border-radius: 10px; border: 1px solid #30363d;}
.sig-green {background:#102a1c; border-left:4px solid #2ea043; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-gold  {background:#2a2210; border-left:4px solid #e3b341; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-red   {background:#2d1416; border-left:4px solid #f85149; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-blue  {background:#102235; border-left:4px solid #58a6ff; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.hero-box  {background:linear-gradient(135deg, #161b22 0%, #1c2430 100%); border:1px solid #388bfd55; padding:12px 14px; border-radius:12px; margin-bottom:12px;}
</style>
""", unsafe_allow_html=True)

APP_VERSION     = "v3.2-global-ev"
DATA_FILE       = "uygulama_verisi_v3.json"
KASA_FILE       = "sanal_kasa_v3_gunluk.json"
ODDS_CACHE_FILE = "global_odds_cache.json"
ET              = ZoneInfo("America/New_York")
TR_TZ           = ZoneInfo("Europe/Istanbul")

# The Odds API tam takım adı -> ESPN kısaltma haritası
TEAM_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
    "Washington Wizards": "WSH"
}

# ==========================================================
# 0) HTTP SESSION (RETRY + HATA KORUMALI)
# ==========================================================
@st.cache_resource
def get_http():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.35, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
    s.mount("https://", ad)
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s

def safe_get_json(url, timeout=10, params=None):
    r = get_http().get(url, timeout=timeout, params=params)
    r.raise_for_status()
    return r.json()

# ==========================================================
# 1) QUANT MATEMATİK MOTORU (POWER DE-VIG, BVN, BOOTSTRAP, CLV)
# ==========================================================
SQ2 = math.sqrt(2.0)
_GX, _GW = np.polynomial.legendre.leggauss(64)
SIG_EFF = {"spread": 13.0, "total": 17.2}

def Phi(x):
    return 0.5 * (1.0 + math.erf(float(x) / SQ2))

def inv_Phi(p):
    """Standart normal ters CDF (binary search, scipy gerekmez, 1e-12 hassasiyet)."""
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    lo, hi = -6.0, 6.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def devig_power_2way(o1, o2):
    """
    Üstel (Power) De-Vig: 2 yönlü piyasadan kasa payını ve favori-sürpriz yanlılığını temizler.
    Dönen: (p1_fair, p2_fair, vig_pct)
    """
    if not o1 or not o2 or o1 <= 1.01 or o2 <= 1.01:
        return None, None, None
    q1, q2 = 1.0 / float(o1), 1.0 / float(o2)
    overround = q1 + q2
    vig = (1.0 - 1.0 / overround) * 100.0
    if overround <= 1.0:
        return q1 / overround, q2 / overround, vig
    lo, hi = 1.0, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (q1 ** mid) + (q2 ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p1, p2 = q1 ** k, q2 ** k
    s = p1 + p2
    return p1 / s, p2 / s, vig

def bvn_upper(h, k, rho):
    a, b = float(h), max(float(h), 0.0) + 9.0
    x = 0.5 * (b - a) * _GX + 0.5 * (b + a)
    phi = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    s = math.sqrt(max(1e-9, 1.0 - rho * rho))
    inner = np.array([Phi((rho * xi - k) / s) for xi in x])
    return float(0.5 * (b - a) * np.sum(_GW * phi * inner))

def htft_probs_bvn(mu_ft, cfg):
    mu1 = cfg["beta"] * mu_ft + cfg["c"]
    s1, sF, r = cfg["s1"], cfg["sF"], cfg["rho"]
    pF  = Phi(mu_ft / sF)
    p11 = bvn_upper((0.5 - mu1) / s1, -mu_ft / sF, r)
    pX1 = max(0.0, bvn_upper((-0.5 - mu1) / s1, -mu_ft / sF, r) - p11)
    p21 = max(0.0, pF - p11 - pX1)
    p22 = bvn_upper((0.5 + mu1) / s1, mu_ft / sF, r)
    pX2 = max(0.0, bvn_upper((-0.5 + mu1) / s1, mu_ft / sF, r) - p22)
    p12 = max(0.0, (1.0 - pF) - p22 - pX2)
    return {"1/1": p11, "X/1": pX1, "2/1": p21, "1/2": p12, "X/2": pX2, "2/2": p22}

def simulate_bootstrap(ou, mu_ft, bs_cfg, seed=42):
    rng = np.random.default_rng(seed)
    bank = np.asarray(bs_cfg["bank"], dtype=float)
    ot_bank = np.asarray(bs_cfg["ot_bank"], dtype=float)
    q_coef = bs_cfg["q_coef"]
    tie_w = float(bs_cfg.get("tie_w", 0.9))
    n = len(bank)

    qt, qm = {}, {}
    for i, q in enumerate(["q1", "q2", "q3", "q4"]):
        bt, bm = q_coef[q]["bt"], q_coef[q]["bm"]
        qt[q] = bt[0] * ou + bt[1] + bank[:, 2 * i]
        qm[q] = bm[0] * mu_ft + bm[1] + bank[:, 2 * i + 1]

    reg_tot = qt["q1"] + qt["q2"] + qt["q3"] + qt["q4"]
    reg_mg  = qm["q1"] + qm["q2"] + qm["q3"] + qm["q4"]
    tie = np.abs(reg_mg) < tie_w
    ot_draw = rng.choice(ot_bank, n)
    ft_tot = reg_tot + np.where(tie, ot_draw, 0.0)
    home_win = np.where(tie, rng.random(n) < 0.5, reg_mg > 0)
    ot_mrg = np.where(home_win, np.maximum(1.0, np.round(ot_draw * 0.28)), -np.maximum(1.0, np.round(ot_draw * 0.28)))
    ft_mg = np.where(tie, ot_mrg, reg_mg)
    return {
        "qt": qt, "qm": qm, "h1_tot": qt["q1"] + qt["q2"], "h1_mg": qm["q1"] + qm["q2"],
        "ft_tot": ft_tot, "ft_mg": ft_mg, "home_win": home_win, "ot": tie
    }

def am_to_dec(val, allow_decimal=False):
    if val is None: return None
    s = str(val).strip().upper()
    if s in ("", "--", "NAN", "NONE", "OFF"): return None
    if s in ("EVEN", "EV", "PK", "PICK"): return 2.00
    try: v = float(s.replace("+", ""))
    except Exception: return None
    if v >= 100:  return round(1.0 + v / 100.0, 3)
    if v <= -100: return round(1.0 + 100.0 / abs(v), 3)
    if allow_decimal and 1.01 <= v <= 60.0: return round(v, 3)
    return None

def checked_home_spread(vegas_sp, h_ml, a_ml):
    if vegas_sp is None or not h_ml or not a_ml or abs(vegas_sp) < 1.5:
        return vegas_sp, False
    if (vegas_sp < 0) != (h_ml < a_ml):
        return None, True
    return vegas_sp, False

def clv_and_ev_close(market_type, line_taken, odds_taken, close_home_sp, close_ou):
    if market_type == "Maç Toplam ÜST" and close_ou is not None:
        clv = float(close_ou) - float(line_taken)
        return round(clv, 2), round(Phi(clv / SIG_EFF["total"]) * float(odds_taken) - 1.0, 4)
    if market_type == "Maç Toplam ALT" and close_ou is not None:
        clv = float(line_taken) - float(close_ou)
        return round(clv, 2), round(Phi(clv / SIG_EFF["total"]) * float(odds_taken) - 1.0, 4)
    if market_type == "Handikap Ev" and close_home_sp is not None:
        clv = float(line_taken) - float(close_home_sp)
        return round(clv, 2), round(Phi(clv / SIG_EFF["spread"]) * float(odds_taken) - 1.0, 4)
    if market_type == "Handikap Dep" and close_home_sp is not None:
        clv = float(line_taken) - (-float(close_home_sp))
        return round(clv, 2), round(Phi(clv / SIG_EFF["spread"]) * float(odds_taken) - 1.0, 4)
    return None, None

# ==========================================================
# 2) THE ODDS API — CANLI GLOBAL ORAN ÇEKİCİ & +EV TARAYICI
# ==========================================================
def get_saved_odds_api_key():
    try:
        k = st.secrets.get("ODDS_API_KEY", "")
        if k and str(k).strip() and "BURAYA_" not in str(k):
            return str(k).strip()
    except Exception:
        pass
    return os.environ.get("ODDS_API_KEY", "").strip()

def load_global_odds_cache():
    if "global_odds_cache" not in st.session_state:
        if os.path.exists(ODDS_CACHE_FILE):
            try:
                with open(ODDS_CACHE_FILE, "r", encoding="utf-8") as f:
                    st.session_state.global_odds_cache = json.load(f)
            except Exception:
                st.session_state.global_odds_cache = None
        else:
            st.session_state.global_odds_cache = None
    return st.session_state.global_odds_cache

def save_global_odds_cache(payload):
    st.session_state.global_odds_cache = payload
    try:
        with open(ODDS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception:
        pass

def fetch_the_odds_api_live(api_key, regions="eu,us", markets="h2h,spreads,totals"):
    """Tek istekle TÜM NBA maçlarının global büro oranlarını çeker (Pinnacle dahil)."""
    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
    params = {
        "apiKey": api_key.strip(),
        "regions": regions,
        "markets": markets,
        "oddsFormat": "decimal"
    }
    r = get_http().get(url, params=params, timeout=15)
    if r.status_code == 401:
        raise ValueError("API Anahtarı geçersiz! The Odds API mailindeki anahtarı kontrol et.")
    if r.status_code == 429:
        raise ValueError("Aylık ücretsiz 500 kredi limitine ulaşıldı veya çok sık istek atıldı.")
    r.raise_for_status()
    payload = {
        "fetched_at": datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M"),
        "regions": regions,
        "remaining": r.headers.get("x-requests-remaining", "?"),
        "used": r.headers.get("x-requests-used", "?"),
        "last_cost": r.headers.get("x-requests-last", "?"),
        "events": r.json()
    }
    save_global_odds_cache(payload)
    return payload

def scan_global_ev_opportunities(events, espn_games=None, min_ev_pct=0.0):
    """
    TOP-DOWN +EV & ARBİTRAJ MOTORU:
    1) Her maçta keskin referans olarak öncelikle PINNACLE'ı (yoksa tüm büroların no-vig ortalamasını) alır.
    2) Power De-Vig ile gerçek saf olasılık ve ima edilen medyan çizgiyi (mu_tot, mu_mrg) çıkarır.
    3) Diğer tüm global büroların MS, Handikap ve Alt/Üst oranlarını tarayıp +EV (%) ve Arbitraj bulur.
    """
    espn_lookup = {}
    for g in (espn_games or []):
        espn_lookup[(g["home"], g["away"])] = g

    opps = []
    arbs = []
    pin_refs = {}  # (home_abbr, away_abbr) -> Pinnacle adil çizgi & olasılıkları (3. Sekme İddaa için!)

    for ev in events:
        h_full = ev.get("home_team", "")
        a_full = ev.get("away_team", "")
        h_abbr = TEAM_NAME_TO_ABBR.get(h_full, h_full[:3].upper())
        a_abbr = TEAM_NAME_TO_ABBR.get(a_full, a_full[:3].upper())
        mac_lbl = f"{h_abbr} vs {a_abbr}"

        try:
            dt_utc = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            # Başlamış maçları canlı oynaklık yüzünden +EV taramasından ayır (opsiyonel etiket)
            is_live = dt_utc <= datetime.now(ZoneInfo("UTC"))
            time_tr = dt_utc.astimezone(TR_TZ).strftime("%d.%m %H:%M")
        except Exception:
            is_live, time_tr = False, "-"

        espn_g = espn_lookup.get((h_abbr, a_abbr))
        espn_id = espn_g["id"] if espn_g else "manual"

        bms = ev.get("bookmakers", []) or []
        if len(bms) < 2:
            continue

        # Tüm büro verilerini pazar bazlı topla
        m_h2h = {}      # book -> (o_home, o_away, title)
        m_spread = {}   # book -> (h_pt, o_home, a_pt, o_away, title)
        m_total = {}    # book -> (pt, o_over, o_under, title)

        for bm in bms:
            bkey = bm.get("key", "")
            btitle = bm.get("title", bkey)
            for mk in bm.get("markets", []) or []:
                mkey = mk.get("key", "")
                outs = mk.get("outcomes", []) or []
                if len(outs) != 2:
                    continue
                if mkey == "h2h":
                    oh = next((float(x["price"]) for x in outs if x.get("name") == h_full), None)
                    oa = next((float(x["price"]) for x in outs if x.get("name") == a_full), None)
                    if oh and oa:
                        m_h2h[bkey] = (oh, oa, btitle)
                elif mkey == "spreads":
                    xh = next((x for x in outs if x.get("name") == h_full), None)
                    xa = next((x for x in outs if x.get("name") == a_full), None)
                    if xh and xa and xh.get("point") is not None and xa.get("point") is not None:
                        m_spread[bkey] = (float(xh["point"]), float(xh["price"]), float(xa["point"]), float(xa["price"]), btitle)
                elif mkey == "totals":
                    xo = next((x for x in outs if str(x.get("name", "")).lower() == "over"), None)
                    xu = next((x for x in outs if str(x.get("name", "")).lower() == "under"), None)
                    if xo and xu and xo.get("point") is not None:
                        m_total[bkey] = (float(xo["point"]), float(xo["price"]), float(xu["price"]), btitle)

        ref_entry = {}

        # ---- 1) MAÇ SONUCU (H2H) TARAMASI ----
        if len(m_h2h) >= 2:
            if "pinnacle" in m_h2h:
                ph, pa, vig_p = devig_power_2way(m_h2h["pinnacle"][0], m_h2h["pinnacle"][1])
                ref_name = f"Pinnacle (Vig:%{vig_p:.1f})"
            else:
                phs = [devig_power_2way(v[0], v[1])[0] for v in m_h2h.values() if devig_power_2way(v[0], v[1])[0]]
                ph = float(np.mean(phs)) if phs else None
                pa = (1.0 - ph) if ph else None
                ref_name = f"Ort.{len(phs)} Büro"

            if ph and pa:
                ref_entry["h2h_ph"] = ph
                ref_entry["h2h_ref"] = ref_name
                # Arbitraj kontrolü
                best_h = max(m_h2h.items(), key=lambda kv: kv[1][0])
                best_a = max(m_h2h.items(), key=lambda kv: kv[1][1])
                arb_sum = (1.0 / best_h[1][0]) + (1.0 / best_a[1][1])
                if arb_sum < 0.999:
                    arbs.append({
                        "Maç": mac_lbl, "Saat": time_tr, "Pazar": "MS (1/2)",
                        "Taraf 1": f"{h_abbr} @ {best_h[1][0]:.2f} ({best_h[1][2]})",
                        "Taraf 2": f"{a_abbr} @ {best_a[1][1]:.2f} ({best_a[1][2]})",
                        "Garanti Kâr %": round((1.0 / arb_sum - 1.0) * 100.0, 2)
                    })
                for bkey, (oh, oa, btitle) in m_h2h.items():
                    if bkey == "pinnacle":
                        continue
                    for side_lbl, dal_kasa, p_fair, odd in [
                        (f"MS 1 ({h_abbr})", "Maç Sonucu 1 (Ev)", ph, oh),
                        (f"MS 2 ({a_abbr})", "Maç Sonucu 2 (Dep)", pa, oa)
                    ]:
                        ev_pct = (p_fair * odd - 1.0) * 100.0
                        if ev_pct >= min_ev_pct:
                            opps.append({
                                "mac": mac_lbl, "home": h_abbr, "away": a_abbr, "event_id": espn_id,
                                "saat": time_tr, "canli": is_live, "pazar": side_lbl, "dal_kasa": dal_kasa,
                                "barem": 0.0, "ref_barem": "-", "buro": btitle,
                                "oran": round(odd, 2), "adil_oran": round(1.0 / max(0.01, p_fair), 2),
                                "p_fair": round(p_fair, 4), "ev_pct": round(ev_pct, 2), "ref": ref_name
                            })

        # ---- 2) HANDİKAP (SPREADS) TARAMASI ----
        if len(m_spread) >= 2:
            if "pinnacle" in m_spread:
                sp_h, oh, sp_a, oa, _ = m_spread["pinnacle"]
                ph, pa, vig_p = devig_power_2way(oh, oa)
                ref_sp_h = sp_h
                mu_mrg_ref = -sp_h + SIG_EFF["spread"] * inv_Phi(ph)
                ref_name = f"Pinnacle {sp_h:+.1f} (Vig:%{vig_p:.1f})"
            else:
                mus = []
                for sp_h, oh, sp_a, oa, _ in m_spread.values():
                    p1, _, _ = devig_power_2way(oh, oa)
                    if p1: mus.append(-sp_h + SIG_EFF["spread"] * inv_Phi(p1))
                mu_mrg_ref = float(np.median(mus)) if mus else None
                ref_sp_h = round(-mu_mrg_ref * 2) / 2 if mu_mrg_ref is not None else None
                ph, pa = None, None
                ref_name = f"Medyan {ref_sp_h:+.1f}" if ref_sp_h is not None else "Medyan"

            if mu_mrg_ref is not None:
                ref_entry["sp_mu_mrg"] = mu_mrg_ref
                ref_entry["sp_line"] = ref_sp_h
                # Aynı barem arbitraj kontrolü
                by_pt = {}
                for bkey, (sph, oh, spa, oa, btitle) in m_spread.items():
                    by_pt.setdefault(sph, []).append((oh, oa, btitle))
                for sph, lst in by_pt.items():
                    if len(lst) < 2: continue
                    bh = max(lst, key=lambda x: x[0])
                    ba = max(lst, key=lambda x: x[1])
                    asum = 1.0 / bh[0] + 1.0 / ba[1]
                    if asum < 0.999:
                        arbs.append({
                            "Maç": mac_lbl, "Saat": time_tr, "Pazar": f"Handikap ({sph:+.1f})",
                            "Taraf 1": f"{h_abbr} {sph:+.1f} @ {bh[0]:.2f} ({bh[2]})",
                            "Taraf 2": f"{a_abbr} {-sph:+.1f} @ {ba[1]:.2f} ({ba[2]})",
                            "Garanti Kâr %": round((1.0 / asum - 1.0) * 100.0, 2)
                        })

                for bkey, (sph, oh, spa, oa, btitle) in m_spread.items():
                    if bkey == "pinnacle":
                        continue
                    # Barem Pinnacle ile birebir aynıysa doğrudan Power De-Vig kullan; farklıysa normal kaydırma yap
                    if "pinnacle" in m_spread and abs(sph - ref_sp_h) < 1e-6 and ph and pa:
                        p_h_fair, p_a_fair = ph, pa
                    else:
                        p_h_fair = Phi((mu_mrg_ref + sph) / SIG_EFF["spread"])
                        p_a_fair = Phi((spa - mu_mrg_ref) / SIG_EFF["spread"])
                    for side_lbl, dal_kasa, br, p_fair, odd in [
                        (f"{h_abbr} {sph:+.1f}", "Handikap Ev", sph, p_h_fair, oh),
                        (f"{a_abbr} {spa:+.1f}", "Handikap Dep", spa, p_a_fair, oa)
                    ]:
                        ev_pct = (p_fair * odd - 1.0) * 100.0
                        if ev_pct >= min_ev_pct:
                            opps.append({
                                "mac": mac_lbl, "home": h_abbr, "away": a_abbr, "event_id": espn_id,
                                "saat": time_tr, "canli": is_live, "pazar": f"Handikap {side_lbl}", "dal_kasa": dal_kasa,
                                "barem": br, "ref_barem": f"{ref_sp_h:+.1f}", "buro": btitle,
                                "oran": round(odd, 2), "adil_oran": round(1.0 / max(0.01, p_fair), 2),
                                "p_fair": round(p_fair, 4), "ev_pct": round(ev_pct, 2), "ref": ref_name
                            })

        # ---- 3) TOPLAM SAYI (ALT / ÜST) TARAMASI ----
        if len(m_total) >= 2:
            if "pinnacle" in m_total:
                pt_p, oo, ou, _ = m_total["pinnacle"]
                po, pu, vig_p = devig_power_2way(oo, ou)
                ref_ou = pt_p
                mu_tot_ref = pt_p + SIG_EFF["total"] * inv_Phi(po)
                ref_name = f"Pinnacle {pt_p:.1f} (Vig:%{vig_p:.1f})"
            else:
                mus = []
                for pt_i, oo, ou, _ in m_total.values():
                    p1, _, _ = devig_power_2way(oo, ou)
                    if p1: mus.append(pt_i + SIG_EFF["total"] * inv_Phi(p1))
                mu_tot_ref = float(np.median(mus)) if mus else None
                ref_ou = round(mu_tot_ref * 2) / 2 if mu_tot_ref is not None else None
                po, pu = None, None
                ref_name = f"Medyan {ref_ou:.1f}" if ref_ou is not None else "Medyan"

            if mu_tot_ref is not None:
                ref_entry["tot_mu"] = mu_tot_ref
                ref_entry["tot_line"] = ref_ou
                by_pt = {}
                for bkey, (pt_i, oo, ou, btitle) in m_total.items():
                    by_pt.setdefault(pt_i, []).append((oo, ou, btitle))
                for pt_i, lst in by_pt.items():
                    if len(lst) < 2: continue
                    bo = max(lst, key=lambda x: x[0])
                    bu = max(lst, key=lambda x: x[1])
                    asum = 1.0 / bo[0] + 1.0 / bu[1]
                    if asum < 0.999:
                        arbs.append({
                            "Maç": mac_lbl, "Saat": time_tr, "Pazar": f"Toplam {pt_i:.1f}",
                            "Taraf 1": f"ÜST @ {bo[0]:.2f} ({bo[2]})",
                            "Taraf 2": f"ALT @ {bu[1]:.2f} ({bu[2]})",
                            "Garanti Kâr %": round((1.0 / asum - 1.0) * 100.0, 2)
                        })

                for bkey, (pt_i, oo, ou, btitle) in m_total.items():
                    if bkey == "pinnacle":
                        continue
                    if "pinnacle" in m_total and abs(pt_i - ref_ou) < 1e-6 and po and pu:
                        p_o_fair, p_u_fair = po, pu
                    else:
                        p_o_fair = Phi((mu_tot_ref - pt_i) / SIG_EFF["total"])
                        p_u_fair = Phi((pt_i - mu_tot_ref) / SIG_EFF["total"])
                    for side_lbl, dal_kasa, p_fair, odd in [
                        (f"{pt_i:.1f} ÜST", "Maç Toplam ÜST", p_o_fair, oo),
                        (f"{pt_i:.1f} ALT", "Maç Toplam ALT", p_u_fair, ou)
                    ]:
                        ev_pct = (p_fair * odd - 1.0) * 100.0
                        if ev_pct >= min_ev_pct:
                            opps.append({
                                "mac": mac_lbl, "home": h_abbr, "away": a_abbr, "event_id": espn_id,
                                "saat": time_tr, "canli": is_live, "pazar": f"Toplam {side_lbl}", "dal_kasa": dal_kasa,
                                "barem": pt_i, "ref_barem": f"{ref_ou:.1f}", "buro": btitle,
                                "oran": round(odd, 2), "adil_oran": round(1.0 / max(0.01, p_fair), 2),
                                "p_fair": round(p_fair, 4), "ev_pct": round(ev_pct, 2), "ref": ref_name
                            })

        if ref_entry:
            pin_refs[(h_abbr, a_abbr)] = ref_entry

    opps.sort(key=lambda x: x["ev_pct"], reverse=True)
    arbs.sort(key=lambda x: x["Garanti Kâr %"], reverse=True)
    return opps, arbs, pin_refs

# ==========================================================
# 3) SAKATLIK (DÜZELTİLMİŞ ON/OFF!) & CANLI SENKRON
# ==========================================================
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")

def norm_name(n):
    s = unicodedata.normalize("NFKD", str(n or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = _SUFFIX.sub("", s)
    return " ".join(s.split())

def match_injured_players(player_list, espn_inj_list):
    by_id = {str(p["player_id"]): p for p in player_list if p.get("player_id")}
    by_nm = {norm_name(p["name"]): p for p in player_list if norm_name(p["name"])}
    hits, misses, seen = [], [], set()
    for o in espn_inj_list:
        p = by_id.get(str(o.get("id", "")))
        if p is None:
            k = norm_name(o.get("name", ""))
            p = by_nm.get(k) if k else None
        if p is not None:
            if p["player_id"] not in seen:
                seen.add(p["player_id"])
                hits.append({**p, "inj_tag": o.get("tag", "YOK"), "is_out": o.get("is_out", False)})
        else:
            misses.append(o)
    return hits, misses

def calc_onoff_injury_shock(team_players, out_ids, damp=0.65):
    """
    V3.2 Düzeltmesi: Kötü takımlarda (ör. MIL) ilk 5 oyuncuları fark yediği için ham On/Off eksi çıkar;
    sakatlandıklarında takım "+1.4 güçlendi" gibi saçma sonuç üretmemesi için pozitif tavan 0.0'a sabitlendi!
    """
    if not out_ids or not team_players:
        return 0.0
    out_set = set(str(x) for x in out_ids)
    rot = [p for p in team_players if p["min"] >= 9.0]
    out_ps = [p for p in rot if str(p["player_id"]) in out_set]
    rest_ps = [p for p in rot if str(p["player_id"]) not in out_set]
    tot_rest_min = sum(p["min"] for p in rest_ps)
    if not out_ps or tot_rest_min <= 0:
        return 0.0

    def eff_beta(p):
        b_ind = max(-4.0, min(7.5, (p["gmsc36"] - 11.2) * 0.52))
        return damp * (0.65 * p["beta"] + 0.35 * b_ind)

    out_min = sum(p["min"] for p in out_ps)
    delta = -sum((p["min"] / 48.0) * eff_beta(p) for p in out_ps)
    delta += sum((out_min * (p["min"] / tot_rest_min) / 48.0) * eff_beta(p) for p in rest_ps)
    # 20+ dk oynayan rotasyon oyuncusunun sakatlığı bir takımı asla yapay olarak güçlendirmez!
    if max(p["min"] for p in out_ps) >= 20.0:
        delta = min(0.0, delta)
    return round(float(np.clip(delta, -8.5, 0.3)), 2)

def elo_update_fixed(he, ae, h_reg, a_reg, hca=63.0, K=20.0):
    mg = h_reg - a_reg
    exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + hca)) / 400.0))
    act = 1.0 if mg > 0 else (0.5 if mg == 0 else 0.0)
    if mg == 0: mult = 1.0
    else:
        win_diff = (he + hca - ae) if mg > 0 else (ae - (he + hca))
        mult = ((abs(mg) + 3.0) ** 0.8) / max(2.5, 7.5 + 0.006 * win_diff)
    k = K * mult
    return round(he + k * (act - exp_h), 1), round(ae - k * (act - exp_h), 1)

def apply_completed_game(ev, teams, d_iso):
    comp = ev["competitions"][0]
    if not comp["status"]["type"].get("completed", False): return 0
    comps = comp.get("competitors", [])
    if len(comps) != 2: return 0
    home = next((c for c in comps if c["homeAway"] == "home"), None)
    away = next((c for c in comps if c["homeAway"] == "away"), None)
    if not home or not away: return 0
    h, a = home["team"]["abbreviation"], away["team"]["abbreviation"]
    if h not in teams or a not in teams: return 0
    h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
    a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
    if len(h_ls) < 4 or len(a_ls) < 4: return 0
    h_pts, a_pts = float(home["score"]), float(away["score"])
    h_reg, a_reg = sum(h_ls[:4]), sum(a_ls[:4])
    mg = h_pts - a_pts
    teams[h]["elo"], teams[a]["elo"] = elo_update_fixed(teams[h]["elo"], teams[a]["elo"], h_reg, a_reg)
    est_pace = max(88.0, (teams[h]["pace"] + teams[a]["pace"]) / 2.0)
    h_off_e, a_off_e = 100.0 * h_reg / est_pace, 100.0 * a_reg / est_pace
    al = 0.14
    for tc, is_h, pts, opp, off_e, def_e, ql, oql, mv in [
        (h, True,  h_reg, a_reg, h_off_e, a_off_e, h_ls[:4], a_ls[:4], mg),
        (a, False, a_reg, h_reg, a_off_e, h_off_e, a_ls[:4], h_ls[:4], -mg),
    ]:
        t = teams[tc]
        t["last_date"] = d_iso
        t["recent_dates"] = (t.get("recent_dates", []) + [d_iso])[-8:]
        t["pts"] = round((1-al)*t["pts"] + al*pts, 2)
        t["opp"] = round((1-al)*t["opp"] + al*opp, 2)
        t["off"] = round((1-al)*t["off"] + al*off_e, 2)
        t["def"] = round((1-al)*t["def"] + al*def_e, 2)
        for qi in range(4):
            t[f"q{qi+1}"]  = round((1-al)*t[f"q{qi+1}"]  + al*ql[qi], 2)
            t[f"oq{qi+1}"] = round((1-al)*t[f"oq{qi+1}"] + al*oql[qi], 2)
        if is_h: t["home_m"] = round((1-al)*t["home_m"] + al*mv, 2)
        else:    t["away_m"] = round((1-al)*t["away_m"] + al*mv, 2)
    return 1

@st.cache_data(ttl=1800)
def load_and_sync_v3():
    if not os.path.exists(DATA_FILE):
        return None, 0, ["`uygulama_verisi_v3.json` dosyası bulunamadı!"], False
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        paket = json.load(f)
    teams, failures = paket["teams"], []
    try: last_dt = datetime.strptime(paket["updated_at"], "%Y-%m-%d").date()
    except Exception: return paket, 0, ["JSON tarih alanı okunamadı."], True
    today_et = datetime.now(ET).date()
    gap_days = (today_et - last_dt).days
    if gap_days <= 0: return paket, 0, [], False
    if gap_days > 21: return paket, 0, [f"JSON paketi {gap_days} gün eski (>21 gün)."], True
    added, cur_d, last_ok_iso = 0, last_dt + timedelta(days=1), paket["updated_at"]
    while cur_d <= today_et:
        d_str, d_iso = cur_d.strftime("%Y%m%d"), cur_d.strftime("%Y-%m-%d")
        try:
            data = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=8)
            day_ok = True
            for ev in data.get("events", []):
                try: added += apply_completed_game(ev, teams, d_iso)
                except Exception as e:
                    day_ok = False; failures.append(f"{d_iso} maç {ev.get('id')}: {type(e).__name__}")
            if day_ok: last_ok_iso = d_iso
        except Exception as e:
            failures.append(f"{d_iso}: {type(e).__name__}")
        cur_d += timedelta(days=1)
    if added > 0 and not failures:
        paket["updated_at"] = last_ok_iso
        paket["total_games"] = int(paket.get("total_games", 0)) + added
    return paket, added, failures, False

@st.cache_data(ttl=300)
def fetch_upcoming_games():
    games, seen, errors = [], set(), []
    now_et = datetime.now(ET)
    for off in [0, 1]:
        d_str = (now_et + timedelta(days=off)).strftime("%Y%m%d")
        try:
            r = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=10)
            for ev in r.get("events", []):
                eid = str(ev["id"])
                if eid in seen: continue
                comp = ev["competitions"][0]
                if comp["status"]["type"].get("completed", False): continue
                comps = comp.get("competitors", [])
                if len(comps) != 2: continue
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away: continue
                h_abbr, a_abbr = home["team"]["abbreviation"], away["team"]["abbreviation"]
                try:
                    dt_utc = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
                    dt_tr = dt_utc.astimezone(TR_TZ).strftime("%d.%m %H:%M")
                    game_et_date = dt_utc.astimezone(ET).date().strftime("%Y-%m-%d")
                except Exception:
                    dt_tr, game_et_date = d_str, None
                odds_list = comp.get("odds", [])
                vegas_ou, vegas_sp, vegas_det, h_ml, a_ml, prov, sp_conf = None, None, "", None, None, "", False
                if odds_list:
                    o0 = odds_list[0]
                    prov = (o0.get("provider") or {}).get("name", "")
                    vegas_ou = o0.get("overUnder")
                    vegas_det = str(o0.get("details") or "").strip()
                    if vegas_det.upper() in ("EVEN", "PK", "PICK"): vegas_sp = 0.0
                    elif vegas_det:
                        ps = vegas_det.split()
                        if len(ps) == 2:
                            try:
                                v = float(ps[1])
                                if ps[0] == h_abbr: vegas_sp = v
                                elif ps[0] == a_abbr: vegas_sp = -v
                            except Exception: pass
                    h_ml = am_to_dec((o0.get("homeTeamOdds") or {}).get("moneyLine"))
                    a_ml = am_to_dec((o0.get("awayTeamOdds") or {}).get("moneyLine"))
                    vegas_sp, sp_conf = checked_home_spread(vegas_sp, h_ml, a_ml)
                seen.add(eid)
                games.append({
                    "id": eid, "time_tr": dt_tr, "et_date": game_et_date,
                    "home": h_abbr, "away": a_abbr, "provider": prov,
                    "vegas_ou": float(vegas_ou) if vegas_ou else None,
                    "vegas_sp": float(vegas_sp) if vegas_sp is not None else None,
                    "sp_conflict": sp_conf, "vegas_det": vegas_det, "h_ml": h_ml, "a_ml": a_ml
                })
        except Exception as e:
            errors.append(f"{d_str}: {type(e).__name__}")
    return games, errors

@st.cache_data(ttl=300)
def fetch_game_injuries(event_id):
    inj_map = {}
    try:
        s = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}", timeout=10)
        for tb in s.get("injuries", []):
            abbr = tb.get("team", {}).get("abbreviation", "")
            plist = []
            for it in tb.get("injuries", []):
                st_str = str(it.get("status") or "").strip()
                if st_str in ("Out", "Doubtful", "Questionable", "Day-To-Day"):
                    ath = it.get("athlete") or {}
                    tag_map = {"Out": "YOK", "Doubtful": "ŞÜPH", "Questionable": "BELİR", "Day-To-Day": "GÜNLÜK"}
                    plist.append({
                        "id": str(ath.get("id", "")),
                        "name": ath.get("displayName", ath.get("shortName", "")),
                        "tag": tag_map.get(st_str, st_str), "is_out": st_str == "Out"
                    })
            inj_map[abbr] = plist
    except Exception:
        pass
    return inj_map

@st.cache_data(ttl=300)
def fetch_recent_results():
    results = {}
    now_et = datetime.now(ET)
    for off in [0, -1, -2, -3, -4]:
        d_str = (now_et + timedelta(days=off)).strftime("%Y%m%d")
        try:
            r = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=10)
            for ev in r.get("events", []):
                comp = ev["competitions"][0]
                if not comp["status"]["type"].get("completed", False): continue
                comps = comp.get("competitors", [])
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away: continue
                h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
                a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
                if len(h_ls) < 4 or len(a_ls) < 4: continue
                results[str(ev["id"])] = {
                    "home": home["team"]["abbreviation"], "away": away["team"]["abbreviation"],
                    "h_pts": float(home["score"]), "a_pts": float(away["score"]),
                    "h_1h": h_ls[0] + h_ls[1], "a_1h": a_ls[0] + a_ls[1],
                    "q1": h_ls[0] + a_ls[0], "q2": h_ls[1] + a_ls[1],
                    "q3": h_ls[2] + a_ls[2], "q4": h_ls[3] + a_ls[3],
                }
        except Exception:
            pass
    return results

def fetch_closing_odds_core(event_id, h_abbr, a_abbr):
    url = f"https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{event_id}/competitions/{event_id}/odds"
    try:
        items = safe_get_json(url, timeout=10).get("items", []) or []
        for it in items[:3]:
            if isinstance(it, dict) and "$ref" in it and "provider" not in it:
                it = safe_get_json(it["$ref"], timeout=8)
            sp_c, ou_c = None, None
            det = str(it.get("details") or "").strip()
            if det.upper() in ("EVEN", "PK", "PICK"): sp_c = 0.0
            elif det:
                ps = det.split()
                if len(ps) == 2:
                    try:
                        v = float(ps[1])
                        sp_c = v if ps[0] == h_abbr else (-v if ps[0] == a_abbr else None)
                    except Exception: pass
            if it.get("overUnder") is not None:
                try: ou_c = float(it.get("overUnder"))
                except Exception: pass
            if sp_c is not None or ou_c is not None:
                return sp_c, ou_c
    except Exception:
        pass
    return None, None

def calc_fatigue(team_dict, game_et_date_str):
    if not game_et_date_str: return 2, 0, 0
    try:
        gd = datetime.strptime(game_et_date_str, "%Y-%m-%d").date()
        ld = datetime.strptime(team_dict["last_date"], "%Y-%m-%d").date()
        rest = max(1, min(5, (gd - ld).days))
    except Exception: return 2, 0, 0
    b2b = 1 if rest == 1 else 0
    g3 = 0
    for ds in set(team_dict.get("recent_dates", [])):
        try:
            dd = datetime.strptime(ds, "%Y-%m-%d").date()
            if 1 <= (gd - dd).days <= 3: g3 += 1
        except Exception: pass
    return rest, b2b, (1 if g3 >= 2 else 0)

def eval_ridge_model(m_cfg, fdict):
    val = float(m_cfg["intercept"])
    for fname, mn, sc, cf in zip(m_cfg["features"], m_cfg["mean"], m_cfg["scale"], m_cfg["coef"]):
        val += ((float(fdict[fname]) - mn) / max(1e-6, sc)) * cf
    return round(val, 2)

def analyze_match_v3(paket, h_code, a_code, vegas_sp, vegas_ou, game_et_date,
                     h_out_ids=None, a_out_ids=None, apply_shock_to_market=False):
    teams, players = paket["teams"], paket["players"]
    ht, at = teams.get(h_code), teams.get(a_code)
    if not ht or not at: return None
    h_rest, h_b2b, h_3in4 = calc_fatigue(ht, game_et_date)
    a_rest, a_b2b, a_3in4 = calc_fatigue(at, game_et_date)

    lg_rtg = float(paket.get("league_avg_rtg", 114.0))
    ot_add = float(paket.get("ot_add", 1.13))
    exp_pace = (ht["pace"] + at["pace"]) / 2.0
    h_exp_reg = exp_pace * (ht["off"] + at["def"] - lg_rtg) / 100.0
    a_exp_reg = exp_pace * (at["off"] + ht["def"] - lg_rtg) / 100.0
    model_tot_raw = h_exp_reg + a_exp_reg + ot_add
    model_mrg_raw = 0.50 * (h_exp_reg - a_exp_reg) + 0.50 * ((ht["elo"] - at["elo"]) / 25.0 + 1.55)

    h_shock = calc_onoff_injury_shock(players.get(h_code, []), h_out_ids)
    a_shock = calc_onoff_injury_shock(players.get(a_code, []), a_out_ids)
    net_shock_mrg = round(h_shock - a_shock, 2)
    tot_shock = round(0.45 * (h_shock + a_shock), 2)

    pred_dtot, pred_dsp = None, None
    if vegas_ou is not None:
        pred_dtot = eval_ridge_model(paket["clv_models"]["d_tot"], {
            "gap_tot": model_tot_raw - vegas_ou, "ou_open": vegas_ou,
            "b2b_sum": h_b2b + a_b2b, "t34_sum": h_3in4 + a_3in4, "exp_pace": exp_pace
        })
    if vegas_sp is not None:
        pred_dsp = eval_ridge_model(paket["clv_models"]["d_sp"], {
            "gap_sp": model_mrg_raw + vegas_sp, "sp_open": vegas_sp,
            "b2b_diff": a_b2b - h_b2b, "t34_diff": a_3in4 - h_3in4, "rest_diff": h_rest - a_rest
        })

    bw = paket["blend_w"]
    sm = 1.0 if apply_shock_to_market else 0.0
    fair_tot = (vegas_ou + bw["tot_open"] * (model_tot_raw - vegas_ou) + sm * tot_shock) if vegas_ou is not None else (model_tot_raw + tot_shock)
    fair_mrg = (-vegas_sp + bw["sp_open"] * (model_mrg_raw + vegas_sp) + sm * net_shock_mrg) if vegas_sp is not None else (model_mrg_raw + net_shock_mrg)

    sim = simulate_bootstrap(fair_tot, fair_mrg, paket["bootstrap"])
    htft = htft_probs_bvn(fair_mrg, paket["htft_bvn"])
    return {
        "model_tot_raw": round(model_tot_raw, 1), "model_mrg_raw": round(model_mrg_raw, 1),
        "fair_tot": round(fair_tot, 1), "fair_mrg": round(fair_mrg, 1),
        "h_shock": h_shock, "a_shock": a_shock, "net_shock_mrg": net_shock_mrg, "tot_shock": tot_shock,
        "pred_dtot": pred_dtot, "pred_dsp": pred_dsp,
        "h_b2b": h_b2b, "a_b2b": a_b2b, "h_3in4": h_3in4, "a_3in4": a_3in4,
        "h_elo": ht["elo"], "a_elo": at["elo"],
        "sim": sim, "htft": htft,
        "q_means": {q: round(float(np.mean(sim["qt"][q])), 1) for q in ["q1", "q2", "q3", "q4"]},
        "h1_mean": round(float(np.mean(sim["h1_tot"])), 1),
        "p_hw": float(np.mean(sim["home_win"])), "p_ot": float(np.mean(sim["ot"]))
    }

def market_prob_from_sim(an, pazar, barem):
    sim, br = an["sim"], float(barem or 0.0)
    if pazar == "İY/MS 1/1 (Ev/Ev)": return an["htft"]["1/1"]
    if pazar == "İY/MS 2/2 (Dep/Dep)": return an["htft"]["2/2"]
    if pazar == "Maç Sonucu 1 (Ev)": return an["p_hw"]
    if pazar == "Maç Sonucu 2 (Dep)": return 1.0 - an["p_hw"]
    if pazar == "Maç Toplam ÜST": return float(np.mean(sim["ft_tot"] > br))
    if pazar == "Maç Toplam ALT": return float(np.mean(sim["ft_tot"] < br))
    if pazar == "Handikap Ev":  return float(np.mean((sim["ft_mg"] + br) > 0))
    if pazar == "Handikap Dep": return float(np.mean((-sim["ft_mg"] + br) > 0))
    if pazar == "1. Yarı ÜST":  return float(np.mean(sim["h1_tot"] > br))
    if pazar == "1. Yarı ALT":  return float(np.mean(sim["h1_tot"] < br))
    if pazar == "2. Çeyrek ALT": return float(np.mean(sim["qt"]["q2"] < br))
    if pazar == "2. Çeyrek ÜST": return float(np.mean(sim["qt"]["q2"] > br))
    if pazar == "3. Çeyrek ÜST": return float(np.mean(sim["qt"]["q3"] > br))
    if pazar == "3. Çeyrek ALT": return float(np.mean(sim["qt"]["q3"] < br))
    return 0.50

# ==========================================================
# 4) SANAL KASA VE SONUÇLANDIRMA
# ==========================================================
def load_kasa():
    if "kasa_v3" not in st.session_state:
        if os.path.exists(KASA_FILE):
            try:
                with open(KASA_FILE, "r", encoding="utf-8") as f:
                    st.session_state.kasa_v3 = json.load(f)
            except Exception:
                st.session_state.kasa_v3 = {"baslangic": 10000.0, "bahisler": [], "iddaa_arsiv": []}
        else:
            st.session_state.kasa_v3 = {"baslangic": 10000.0, "bahisler": [], "iddaa_arsiv": []}
    if "kupon_v3" not in st.session_state:
        st.session_state.kupon_v3 = []
    st.session_state.kasa_v3.setdefault("iddaa_arsiv", [])
    return st.session_state.kasa_v3

def save_kasa(data):
    st.session_state.kasa_v3 = data
    try:
        with open(KASA_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def eval_leg_result(event_id, pazar, barem, res_map):
    if event_id not in res_map: return "Bekliyor"
    r, br = res_map[event_id], float(barem or 0.0)
    if pazar == "Maç Sonucu 1 (Ev)": return "Kazandı" if r["h_pts"] > r["a_pts"] else "Kaybetti"
    if pazar == "Maç Sonucu 2 (Dep)": return "Kazandı" if r["a_pts"] > r["h_pts"] else "Kaybetti"
    if pazar == "İY/MS 1/1 (Ev/Ev)": return "Kazandı" if (r["h_1h"] > r["a_1h"] and r["h_pts"] > r["a_pts"]) else "Kaybetti"
    if pazar == "İY/MS 2/2 (Dep/Dep)": return "Kazandı" if (r["a_1h"] > r["h_1h"] and r["a_pts"] > r["h_pts"]) else "Kaybetti"
    if pazar == "Maç Toplam ÜST":
        t = r["h_pts"] + r["a_pts"]; return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "Maç Toplam ALT":
        t = r["h_pts"] + r["a_pts"]; return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "Handikap Ev":
        d = r["h_pts"] + br - r["a_pts"]; return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    if pazar == "Handikap Dep":
        d = r["a_pts"] + br - r["h_pts"]; return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    if pazar == "1. Yarı ÜST":
        t = r["h_1h"] + r["a_1h"]; return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "1. Yarı ALT":
        t = r["h_1h"] + r["a_1h"]; return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "2. Çeyrek ALT": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] < br else "Kaybetti")
    if pazar == "2. Çeyrek ÜST": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ÜST": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ALT": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] < br else "Kaybetti")
    return "Bekliyor"

# ==========================================================
# ANA ARAYÜZ
# ==========================================================
paket, synced_cnt, sync_warns, stale_err = load_and_sync_v3()
kasa = load_kasa()
games, g_errs = fetch_upcoming_games()
odds_cache = load_global_odds_cache()

st.markdown("## 🏀 NBA Pro Radar `V3.2 GLOBAL +EV`")
if not paket:
    st.error("⚠️ `uygulama_verisi_v3.json` bulunamadı!")
    st.stop()

st.caption(f"{paket['total_games']:,} Maç | Güncelleme: {paket['updated_at']} (+{synced_cnt} canlı) | Pinnacle Top-Down +V3 Quant")
if stale_err:
    for w in sync_warns: st.error(f"🚨 {w}")
elif sync_warns:
    st.warning("⚠️ Senkron uyarısı: " + "; ".join(sync_warns[:2]))

tab_ev, tab_rad, tab_id, tab_kup, tab_kasa = st.tabs([
    "🌍 +EV Tara", "📡 Radar", "🎯 İddaa", "🎫 Kupon", "📊 Kasa"
])

pin_refs = {}

# ==========================================================
# SEKME 1: CANLI GLOBAL +EV & ARBİTRAJ TARAYICI (PINNACLE REFERANSLI!)
# ==========================================================
with tab_ev:
    st.markdown("### 🌍 Canlı Global +EV & Arbitraj Tarayıcı")
    st.caption("Pinnacle'ın kasa payı temizlenmiş (Power De-Vig) gerçek adil fiyatına göre 15–25 global büroda **oynamaya değer (+EV)** oranları tek tıkla tarar.")

    saved_key = get_saved_odds_api_key()
    if saved_key:
        api_key = saved_key
    else:
        api_key = st.text_input("🔑 The Odds API Anahtarı (Streamlit Secrets'ta yoksa buraya yapıştır):", type="password")

    c_mod, c_btn = st.columns([3, 2])
    bolge_sec = c_mod.selectbox("Tarama Kapsamı (Kredi Tasarrufu):", [
        "eu,us (Önerilen: Pinnacle + ABD/AB — 6 kredi)",
        "eu (Ekonomik: Pinnacle + AB — 3 kredi)",
        "eu,us,uk (Tam Global: AB+ABD+UK — 9 kredi)"
    ])
    reg_code = bolge_sec.split()[0]

    if c_btn.button("🔄 Canlı Global Oranları Çek", use_container_width=True, type="primary"):
        if not api_key:
            st.error("Önce The Odds API anahtarını Streamlit Secrets'a ekle veya yukarıdaki kutuya yapıştır!")
        else:
            with st.spinner("Pinnacle + global bürolar taranıyor..."):
                try:
                    odds_cache = fetch_the_odds_api_live(api_key, regions=reg_code)
                    st.success(f"✅ {len(odds_cache['events'])} maç çekildi! Kalan aylık kredi: {odds_cache['remaining']}")
                except Exception as e:
                    st.error(f"Çekim hatası: {e}")

    if not odds_cache or not odds_cache.get("events"):
        st.info("👆 Yukarıdaki **'Canlı Global Oranları Çek'** butonuna bastığında, tüm yaklaşan NBA maçlarındaki gerçek global oranlar çekilip **oynamaya değer mi?** diye sıralanacak.")
    else:
        st.caption(
            f"🕒 Son Çekim: **{odds_cache['fetched_at']}** | Bölge: `{odds_cache['regions']}` | "
            f"Maç: **{len(odds_cache['events'])}** | Kalan Kredi: **{odds_cache['remaining']}** (Son işlem: {odds_cache['last_cost']} kr)"
        )

        f1, f2, f3 = st.columns(3)
        min_ev = f1.slider("En Az +EV (%)", min_value=-2.0, max_value=8.0, value=1.5, step=0.5)
        hide_live = f2.toggle("Sadece Başlamamış Maçlar", value=True)
        only_best_per_game = f3.toggle("Maç/Pazar Başı En İyi Büro", value=True)

        opps, arbs, pin_refs = scan_global_ev_opportunities(odds_cache["events"], espn_games=games, min_ev_pct=min_ev)
        if hide_live:
            opps = [x for x in opps if not x["canli"]]
        if only_best_per_game:
            seen_mp, filtered = set(), []
            for x in opps:
                k = (x["mac"], x["pazar"])
                if k not in seen_mp:
                    seen_mp.add(k); filtered.append(x)
            opps = filtered

        # 1) ARBİTRAJ (SUREBET) VARSA EN TEPEDE GÖSTER!
        if arbs:
            st.markdown("<div class='sig-green'>⚡ <b>MATEMATİKSEL ARBİTRAJ (SUREBET) YAKALANDI!</b></div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(arbs), use_container_width=True, hide_index=True)

        # 2) +EV FIRSAT LİSTESİ (OYNAMAYA DEĞER Mİ?)
        st.markdown(f"#### 🎯 Oynamaya Değer Global Fırsatlar ({len(opps)} sonuç)")
        if not opps:
            st.warning(f"Şu an **+%{min_ev:.1f}** üstü +EV fırsat yok — piyasa çok dengeli, **oynamamak en doğru karar!** (Göz atmak için eşiği -1.0'a çekebilirsin.)")
        else:
            for idx, op in enumerate(opps[:25]):
                if op["ev_pct"] >= 3.0:
                    css, rozet = "sig-green", f"🔥 GÜÇLÜ +EV (+%{op['ev_pct']:.1f}) — OYNAMAYA DEĞER"
                elif op["ev_pct"] >= 1.5:
                    css, rozet = "sig-blue", f"🟢 POZİTİF EV (+%{op['ev_pct']:.1f}) — DEĞERLİ"
                else:
                    css, rozet = "sig-gold", f"🟡 SINIRDA ({op['ev_pct']:+.1f}%) — BEKLE/İZLE"

                with st.container(border=True):
                    st.markdown(
                        f"<div class='{css}'><b>{rozet}</b><br>"
                        f"<b>{op['mac']}</b> ({op['saat']}) | Seçim: <b>{op['pazar']}</b><br>"
                        f"🏦 Büro: <b>{op['buro']}</b> @ <b>{op['oran']:.2f}</b> | Adil Oran: <b>{op['adil_oran']:.2f}</b> (`%{op['p_fair']*100:.1f}`)<br>"
                        f"📏 Referans: {op['ref']}</div>",
                        unsafe_allow_html=True
                    )
                    c_a, c_b = st.columns(2)
                    if c_a.button("💾 100 TL Sanal Kasaya Yaz", key=f"ev_save_{idx}", use_container_width=True):
                        kasa["bahisler"].append({
                            "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                            "is_placebo": False, "tip": "Global +EV", "dal": op["dal_kasa"],
                            "mac": op["mac"], "home": op["home"], "away": op["away"], "event_id": op["event_id"],
                            "detay": f"{op['mac']} | {op['pazar']} [{op['buro']}@{op['oran']:.2f}]",
                            "barem": op["barem"], "ref_ou": None, "ref_sp": None,
                            "ayaklar": [{"event_id": op["event_id"], "mac": op["mac"], "pazar": op["dal_kasa"], "barem": op["barem"]}],
                            "model_p": op["p_fair"], "ev_iddaa": -0.18, "ev_global": round(op["ev_pct"] / 100.0, 4),
                            "iddaa_o": 1.64, "global_o": op["oran"], "tutar": 100.0, "durum": "Bekliyor",
                            "close_sp": None, "close_ou": None, "clv": None, "ev_close": None,
                            "not": f"Ref: {op['ref']} | +EV:%{op['ev_pct']}"
                        })
                        save_kasa(kasa)
                        st.success("100 TL Sanal Kasa & CLV Günlüğüne kaydedildi!")
                    if c_b.button("🎫 Kupona Ekle", key=f"ev_kup_{idx}", use_container_width=True):
                        st.session_state.kupon_v3.append({
                            "event_id": op["event_id"], "mac": op["mac"], "pazar": op["dal_kasa"],
                            "barem": op["barem"], "iddaa_o": 1.64, "global_o": op["oran"], "prob": op["p_fair"]
                        })
                        st.success("Kupon sekmesine eklendi!")

# ==========================================================
# SEKME 2: V3 QUANT RADAR + TEK BAKIŞTA ÖZET TABLOSU
# ==========================================================
with tab_rad:
    if not games:
        st.info("Şu an yaklaşan NBA maçı görünmüyor.")
    else:
        summary_rows = []
        analyzed_cards = []
        for g in games:
            inj = fetch_game_injuries(g["id"])
            h_hits, h_miss = match_injured_players(paket["players"].get(g["home"], []), inj.get(g["home"], []))
            a_hits, a_miss = match_injured_players(paket["players"].get(g["away"], []), inj.get(g["away"], []))
            h_fresh = [p["player_id"] for p in h_hits if p["is_out"] and p["played_l10"] >= 3]
            a_fresh = [p["player_id"] for p in a_hits if p["is_out"] and p["played_l10"] >= 3]

            # Eğer Pinnacle verisi çekildiyse onu öncelikli referans kullan!
            pr_pin = pin_refs.get((g["home"], g["away"]), {})
            use_sp = pr_pin.get("sp_line", g["vegas_sp"])
            use_ou = pr_pin.get("tot_line", g["vegas_ou"])

            an = analyze_match_v3(paket, g["home"], g["away"], use_sp, use_ou, g["et_date"], h_fresh, a_fresh, False)
            if not an: continue
            analyzed_cards.append((g, an, h_hits, a_hits, h_miss, a_miss, use_sp, use_ou))

            p11 = an["htft"]["1/1"]
            durum = []
            if abs(an["net_shock_mrg"]) >= 2.0: durum.append(f"⚡Şok {an['net_shock_mrg']:+.1f}")
            if an["pred_dtot"] is not None and abs(an["pred_dtot"]) >= 1.2: durum.append(f"📈Top {an['pred_dtot']:+.1f}")
            summary_rows.append({
                "Maç": f"{g['home']}-{g['away']}", "Saat": g["time_tr"][6:],
                "Barem": f"{use_ou or '-'}", "Hnd": f"{use_sp:+.1f}" if use_sp is not None else "-",
                "Adil 1/1": round(1.0 / max(0.02, p11), 2),
                "3Ç": an["q_means"]["q3"],
                "Sinyal": " | ".join(durum) if durum else "Dengeli"
            })

        if summary_rows:
            st.markdown("#### 📋 Tek Bakışta Günün Özet Tablosu")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        only_sig = st.toggle("🔍 Sadece Şok / Hareket Olan Maçları Göster", value=False)
        for g, an, h_hits, a_hits, h_miss, a_miss, use_sp, use_ou in analyzed_cards:
            has_sig = (abs(an["net_shock_mrg"]) >= 2.0) or (an["pred_dtot"] is not None and abs(an["pred_dtot"]) >= 1.2)
            if only_sig and not has_sig:
                continue
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {g['home']} vs {g['away']}")
                c2.caption(f"🕒 {g['time_tr']}")
                if g["sp_conflict"]:
                    st.error("🚨 Handikap-Moneyline işaret çelişkisi tespit edildi!")
                tags = [f"Elo: {an['h_elo']:.0f} vs {an['a_elo']:.0f}"]
                if an["h_b2b"]: tags.append(f"⚠️ **{g['home']} B2B**")
                if an["a_b2b"]: tags.append(f"⚠️ **{g['away']} B2B**")
                if an["h_3in4"]: tags.append(f"😴 {g['home']} 3g/4m")
                if an["a_3in4"]: tags.append(f"😴 {g['away']} 3g/4m")
                st.caption(" | ".join(tags))

                m1, m2, m3 = st.columns(3)
                m1.metric("Piyasa / Adil Top", f"{use_ou or '-'} / {an['fair_tot']:.1f}", f"Ham: {an['model_tot_raw']:.1f}")
                m2.metric("Handikap / Kazanma", f"{use_sp:+.1f}" if use_sp is not None else "-", f"Ev %{an['p_hw']*100:.0f} | Dep %{(1-an['p_hw'])*100:.0f}")
                m3.metric("Taze On/Off Şok", f"{an['net_shock_mrg']:+.1f} sy", f"Ev:{an['h_shock']:+.1f} Dep:{an['a_shock']:+.1f}")

                p11, p22 = an["htft"]["1/1"], an["htft"]["2/2"]
                st.caption(f"📐 **Adil İY/MS (BVN):** 1/1 `%{p11*100:.1f}` (`{1/max(0.02,p11):.2f}`) • 2/2 `%{p22*100:.1f}` (`{1/max(0.02,p22):.2f}`) | OT: `%{an['p_ot']*100:.1f}`")
                qm = an["q_means"]
                st.caption(f"⏱️ **Bootstrap:** 1Y `{an['h1_mean']}` | 1Ç:`{qm['q1']}` • 2Ç:`{qm['q2']}` • 3Ç:`{qm['q3']}` • 4Ç:`{qm['q4']}`")
                if h_hits:
                    st.caption(f"🏥 {g['home']}: " + ", ".join(f"{p['name']}({p['inj_tag']}|{'TAZE' if p['played_l10']>=3 else 'ESKİ'})" for p in h_hits[:5]))
                if a_hits:
                    st.caption(f"🏥 {g['away']}: " + ", ".join(f"{p['name']}({p['inj_tag']}|{'TAZE' if p['played_l10']>=3 else 'ESKİ'})" for p in a_hits[:5]))

                if abs(an["net_shock_mrg"]) >= 2.0:
                    yon_sh = f"{g['home']} lehine" if an["net_shock_mrg"] > 0 else f"{g['away']} lehine"
                    st.markdown(f"<div class='sig-green'>⚡ <b>TAZE ON/OFF ŞOK ({an['net_shock_mrg']:+.1f} sy -> {yon_sh}):</b> Piyasa henüz kaymadıysa 3. Sekmede EV kontrol et!</div>", unsafe_allow_html=True)
                if an["pred_dtot"] is not None and abs(an["pred_dtot"]) >= 1.2:
                    ym = "YUKARI (ÜST)" if an["pred_dtot"] > 0 else "AŞAĞI (ALT)"
                    st.markdown(f"<div class='sig-blue'>📈 <b>ZAMANLAMA RADARI:</b> Barem kapanışa <b>{an['pred_dtot']:+.1f} sy {ym}</b> kayabilir.</div>", unsafe_allow_html=True)

# ==========================================================
# SEKME 3: İDDAA BAYAT FİYAT DEDEKTÖRÜ & MANUEL EV
# ==========================================================
with tab_id:
    st.markdown("### 🎯 İddaa & Manuel Bayat Fiyat Dedektörü")
    if games:
        g_lbls = [f"{g['home']} vs {g['away']} ({g['time_tr']})" for g in games]
        s_idx = st.selectbox("Maç Seç:", range(len(games)), format_func=lambda i: g_lbls[i])
        sg = games[s_idx]
        h_code, a_code, ev_id, et_d = sg["home"], sg["away"], sg["id"], sg["et_date"]
        pr_pin = pin_refs.get((h_code, a_code), {})
        v_sp = pr_pin.get("sp_line", sg["vegas_sp"])
        v_ou = pr_pin.get("tot_line", sg["vegas_ou"])
        gl_h_ml, gl_a_ml = sg["h_ml"], sg["a_ml"]
        inj = fetch_game_injuries(ev_id)
        h_hits, _ = match_injured_players(paket["players"].get(h_code, []), inj.get(h_code, []))
        a_hits, _ = match_injured_players(paket["players"].get(a_code, []), inj.get(a_code, []))
        def_h_ids = {p["player_id"] for p in h_hits if p["is_out"] and p["played_l10"] >= 3}
        def_a_ids = {p["player_id"] for p in a_hits if p["is_out"] and p["played_l10"] >= 3}
    else:
        t_list = sorted(paket["teams"].keys())
        c1, c2 = st.columns(2)
        h_code, a_code = c1.selectbox("Ev", t_list, 0), c2.selectbox("Dep", t_list, 1)
        v_sp, v_ou, ev_id, et_d, gl_h_ml, gl_a_ml = None, None, "manual", None, None, None
        def_h_ids, def_a_ids = set(), set()

    apply_sh = st.toggle("⚡ Taze Sakatlık Şokunu Piyasaya Ekle (Haber henüz fiyatlanmadıysa AÇ)", value=False)
    def make_pmap(tc):
        return {f"{p['name']} (β:{p['beta']:+.1f}|{p['min']:.0f}dk|{'ESKİ' if p['played_l10']<3 else str(p['played_l10'])+'/10m'})": p["player_id"]
                for p in paket["players"].get(tc, [])}
    h_pmap, a_pmap = make_pmap(h_code), make_pmap(a_code)
    ch, ca = st.columns(2)
    h_sel = ch.multiselect(f"{h_code} Eksikler", list(h_pmap.keys()), default=[l for l, pid in h_pmap.items() if pid in def_h_ids])
    a_sel = ca.multiselect(f"{a_code} Eksikler", list(a_pmap.keys()), default=[l for l, pid in a_pmap.items() if pid in def_a_ids])

    an = analyze_match_v3(paket, h_code, a_code, v_sp, v_ou, et_d, [h_pmap[x] for x in h_sel], [a_pmap[x] for x in a_sel], apply_sh)
    if an:
        pazar = st.selectbox("Bahis Dalı:", [
            "Maç Toplam ÜST", "Maç Toplam ALT", "Handikap Ev", "Handikap Dep",
            "İY/MS 1/1 (Ev/Ev)", "İY/MS 2/2 (Dep/Dep)",
            "3. Çeyrek ÜST", "3. Çeyrek ALT", "2. Çeyrek ALT", "2. Çeyrek ÜST",
            "1. Yarı ÜST", "1. Yarı ALT", "Maç Sonucu 1 (Ev)", "Maç Sonucu 2 (Dep)"
        ])
        cb, cid, cgl = st.columns(3)
        barem = 0.0
        if any(k in pazar for k in ("ÜST", "ALT", "Handikap")):
            if "Maç Toplam" in pazar: db = v_ou or an["fair_tot"]
            elif "1. Yarı" in pazar: db = an["h1_mean"]
            elif "2. Çeyrek" in pazar: db = an["q_means"]["q2"]
            elif "3. Çeyrek" in pazar: db = an["q_means"]["q3"]
            elif pazar == "Handikap Ev": db = v_sp if v_sp is not None else -round(an["fair_mrg"]*2)/2
            else: db = -v_sp if v_sp is not None else round(an["fair_mrg"]*2)/2
            barem = cb.number_input("Alınan Barem:", value=float(round(db*2)/2), step=0.5)
        else:
            cb.caption("Barem: Yok")

        iddaa_o  = cid.number_input("İddaa Oranı:", min_value=1.01, max_value=25.0, value=1.64, step=0.02)
        global_o = cgl.number_input("Global Ref Oran:", min_value=1.01, max_value=25.0, value=1.91, step=0.02)

        prob = market_prob_from_sim(an, pazar, barem)
        adil_o = round(1.0 / max(0.02, prob), 2)
        ev_id_v, ev_gl_v = prob * iddaa_o - 1.0, prob * global_o - 1.0
        best_ev = max(ev_id_v, ev_gl_v)
        css = "sig-green" if best_ev >= 0.02 else ("sig-gold" if best_ev >= -0.01 else "sig-red")
        etk = "🟢 OYNAMAYA DEĞER (+EV)" if best_ev >= 0.02 else ("🟡 SINIRDA" if best_ev >= -0.01 else "🔴 DEĞERSİZ (PAS GEÇ)")
        st.markdown(
            f"<div class='{css}'><b>{etk}</b> | Adil İhtimal: <b>%{prob*100:.1f}</b> (Adil Oran: <b>{adil_o:.2f}</b>)<br>"
            f"🇹🇷 İddaa ({iddaa_o:.2f}) -> EV: <b>{ev_id_v*100:+.1f}%</b> | 🌍 Global ({global_o:.2f}) -> EV: <b>{ev_gl_v*100:+.1f}%</b></div>",
            unsafe_allow_html=True
        )
        b1, b2, b3 = st.columns(3)
        if b1.button("💾 100 TL Günlüğe Yaz", use_container_width=True):
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "is_placebo": False, "tip": "Tekli", "dal": pazar, "mac": f"{h_code}-{a_code}",
                "home": h_code, "away": a_code, "event_id": ev_id,
                "detay": f"{h_code}-{a_code} | {pazar} ({barem or '-'})",
                "barem": barem, "ref_ou": v_ou, "ref_sp": v_sp,
                "ayaklar": [{"event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar, "barem": barem}],
                "model_p": round(prob, 4), "ev_iddaa": round(ev_id_v, 4), "ev_global": round(ev_gl_v, 4),
                "iddaa_o": iddaa_o, "global_o": global_o, "tutar": 100.0, "durum": "Bekliyor",
                "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": ""
            })
            save_kasa(kasa); st.success("100 TL Günlüğe yazıldı!")
        if b2.button("📁 İddaa Arşivle", use_container_width=True):
            kasa["iddaa_arsiv"].append({
                "ts_tr": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar,
                "iddaa_barem": barem, "iddaa_oran": iddaa_o, "ref_ou": v_ou, "ref_sp": v_sp,
                "adil_p": round(prob, 4), "adil_oran": adil_o, "ev_iddaa": round(ev_id_v, 4)
            })
            save_kasa(kasa); st.success("İddaa arşivine kaydedildi!")
        if b3.button("🎫 Kupona Ekle", use_container_width=True):
            st.session_state.kupon_v3.append({
                "event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar, "barem": barem,
                "iddaa_o": iddaa_o, "global_o": global_o, "prob": round(prob, 4)
            })
            st.success("Kupon sekmesine eklendi!")

# ==========================================================
# SEKME 4: KUPON EV DENETÇİSİ
# ==========================================================
with tab_kup:
    st.markdown("### 🎫 Kupon EV Denetçisi (2'li – 3'lü)")
    ayaklar = st.session_state.kupon_v3
    if not ayaklar:
        st.info("Kupon boş. 1. Sekmedeki `+EV` kartlarından veya 3. Sekmeden seçim ekle.")
    else:
        oid, ogl, prb, bad_leg, maclar = 1.0, 1.0, 1.0, False, []
        for i, a in enumerate(ayaklar):
            ev_b = max(a["prob"]*a["iddaa_o"]-1, a["prob"]*a["global_o"]-1)
            if ev_b < 0: bad_leg = True
            oid *= a["iddaa_o"]; ogl *= a["global_o"]; prb *= a["prob"]; maclar.append(a["mac"])
            ik = "🟢" if ev_b >= 0.015 else ("🟡" if ev_b >= 0 else "🔴")
            c1, c2 = st.columns([5, 1])
            c1.write(f"{ik} **{i+1}. {a['mac']}** — {a['pazar']} ({a['barem'] or '-'}) | Gl:`{a['global_o']:.2f}` | `%{a['prob']*100:.1f}`")
            if c2.button("🗑️", key=f"dk_{i}"): ayaklar.pop(i); st.rerun()
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam Oran (İd/Gl)", f"{oid:.2f} / {ogl:.2f}")
        m2.metric("Tutma Şansı", f"%{prb*100:.1f}")
        m3.metric("Kupon EV (İd/Gl)", f"{(prb*oid-1)*100:+.1f}% / {(prb*ogl-1)*100:+.1f}%")
        if bad_leg: st.error("🚫 Kuponda negatif EV'li ayak var!")
        if len(maclar) != len(set(maclar)): st.warning("⚠️ Aynı maçtan 2 ayak seçildi (korelasyon uyarısı).")
        c1, c2 = st.columns(2)
        if c1.button("💾 100 TL Kombine Kaydet", use_container_width=True):
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "is_placebo": False, "tip": f"{len(ayaklar)}'li Kombine", "dal": f"{len(ayaklar)}'li Kombine",
                "mac": "Kombine", "home": "", "away": "", "event_id": "kombine",
                "detay": " + ".join(f"{x['mac']}({x['pazar']})" for x in ayaklar),
                "barem": 0, "ref_ou": None, "ref_sp": None, "ayaklar": copy.deepcopy(ayaklar),
                "model_p": round(prb, 4), "ev_iddaa": round(prb*oid-1, 4), "ev_global": round(prb*ogl-1, 4),
                "iddaa_o": round(oid, 2), "global_o": round(ogl, 2), "tutar": 100.0, "durum": "Bekliyor",
                "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": ""
            })
            save_kasa(kasa); st.session_state.kupon_v3 = []; st.success("Kaydedildi!"); st.rerun()
        if c2.button("🧹 Temizle", use_container_width=True):
            st.session_state.kupon_v3 = []; st.rerun()

# ==========================================================
# SEKME 5: CLV + PLASEBO + SANAL KASA
# ==========================================================
with tab_kasa:
    st.markdown("### 📊 1 Aylık CLV & Sanal Kasa")
    bahisler = kasa["bahisler"]
    cb1, cb2 = st.columns(2)
    if cb1.button("🔄 Sonuç + Kapanış CLV Çek", use_container_width=True):
        res_map = fetch_recent_results()
        ur, uc = 0, 0
        for b in bahisler:
            if b["durum"] == "Bekliyor":
                legs = b.get("ayaklar") or []
                if legs:
                    rl = [eval_leg_result(lg["event_id"], lg["pazar"], lg.get("barem", 0), res_map) for lg in legs]
                    if "Kaybetti" in rl: b["durum"] = "Kaybetti"; ur += 1
                    elif "Bekliyor" not in rl:
                        b["durum"] = "İade" if all(x == "İade" for x in rl) else "Kazandı"; ur += 1
            if b["durum"] != "Bekliyor" and b.get("clv") is None and b.get("event_id") not in (None, "", "manual", "kombine"):
                if b["dal"] in ("Maç Toplam ÜST", "Maç Toplam ALT", "Handikap Ev", "Handikap Dep"):
                    spc, ouc = fetch_closing_odds_core(b["event_id"], b.get("home", ""), b.get("away", ""))
                    if spc is not None or ouc is not None:
                        b["close_sp"], b["close_ou"] = spc, ouc
                        b["clv"], b["ev_close"] = clv_and_ev_close(b["dal"], b["barem"], b["global_o"], spc, ouc)
                        uc += 1
        save_kasa(kasa); st.success(f"✅ {ur} sonuçlandı | {uc} kapanış CLV çekildi!"); st.rerun()

    if cb2.button("🎲 Günün Plasebosunu Kaydet", use_container_width=True):
        vg = [g for g in games if g["vegas_ou"] is not None and g["vegas_sp"] is not None]
        if vg:
            rg = random.choice(vg)
            rp = random.choice(["Maç Toplam ÜST", "Maç Toplam ALT", "Handikap Ev", "Handikap Dep"])
            rbr = rg["vegas_ou"] if "Toplam" in rp else (rg["vegas_sp"] if rp == "Handikap Ev" else -rg["vegas_sp"])
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "is_placebo": True, "tip": "Plasebo", "dal": rp, "mac": f"{rg['home']}-{rg['away']}",
                "home": rg["home"], "away": rg["away"], "event_id": rg["id"],
                "detay": f"[PLASEBO] {rg['home']}-{rg['away']} | {rp} ({rbr})",
                "barem": rbr, "ref_ou": rg["vegas_ou"], "ref_sp": rg["vegas_sp"],
                "ayaklar": [{"event_id": rg["id"], "mac": f"{rg['home']}-{rg['away']}", "pazar": rp, "barem": rbr}],
                "model_p": 0.50, "ev_iddaa": -0.18, "ev_global": -0.045, "iddaa_o": 1.64, "global_o": 1.91,
                "tutar": 100.0, "durum": "Bekliyor", "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": "Plasebo"
            })
            save_kasa(kasa); st.rerun()

    real_b = [b for b in bahisler if not b.get("is_placebo", False)]
    plac_b = [b for b in bahisler if b.get("is_placebo", False)]
    clv_rows = [b for b in real_b if b.get("clv") is not None]
    if clv_rows:
        dfc = pd.DataFrame(clv_rows)
        gc = dfc.groupby("event_id")[["clv", "ev_close"]].mean()
        mc, me = float(dfc["clv"].mean()), float(dfc["ev_close"].mean())
        se = float(gc["clv"].std(ddof=1) / math.sqrt(len(gc))) if len(gc) >= 2 else 0.0
        t_v = (mc / se) if se > 1e-6 else 0.0
        c1, c2, c3 = st.columns(3)
        c1.metric("Ort. CLV", f"{mc:+.2f} sy", f"t = {t_v:+.2f} ({len(dfc)}b)")
        c2.metric("Ort. EV_kapanış", f"{me*100:+.1f}%", f"Geçme: %{(dfc['clv']>0).mean()*100:.0f}")
        pc = [b["clv"] for b in plac_b if b.get("clv") is not None]
        c3.metric("Plasebo CLV", f"{np.mean(pc):+.2f} sy" if pc else "-", f"{len(pc)} plasebo")

    biten = [b for b in real_b if b["durum"] in ("Kazandı", "Kaybetti")]
    k_id = kasa["baslangic"] + sum(b["tutar"]*(b["iddaa_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"] for b in biten)
    k_gl = kasa["baslangic"] + sum(b["tutar"]*(b["global_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"] for b in biten)
    kaz = sum(1 for b in biten if b["durum"] == "Kazandı")
    m1, m2, m3 = st.columns(3)
    m1.metric("🇹🇷 İddaa Kasa", f"{k_id:,.0f} TL", f"{k_id-kasa['baslangic']:+,.0f}")
    m2.metric("🌍 Global Kasa", f"{k_gl:,.0f} TL", f"{k_gl-kasa['baslangic']:+,.0f}")
    m3.metric("Tutan / Biten", f"{kaz} / {len(biten)}", f"%{kaz/len(biten)*100:.0f}" if biten else "-")

    if biten:
        hi, hg = [kasa["baslangic"]], [kasa["baslangic"]]
        ci, cg = kasa["baslangic"], kasa["baslangic"]
        for b in biten:
            ci += b["tutar"]*(b["iddaa_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"]
            cg += b["tutar"]*(b["global_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"]
            hi.append(ci); hg.append(cg)
        st.line_chart(pd.DataFrame({"İddaa": hi, "Global": hg}))

    for i in range(len(bahisler) - 1, -1, -1):
        b = bahisler[i]
        ik = "🎲" if b.get("is_placebo") else ("⏳" if b["durum"]=="Bekliyor" else ("✅" if b["durum"]=="Kazandı" else ("🔁" if b["durum"]=="İade" else "❌")))
        cs = f" | CLV:`{b['clv']:+.1f}`" if b.get("clv") is not None else ""
        with st.container(border=True):
            st.write(f"{ik} **{b['tarih']}** | {b['detay']}")
            st.caption(f"{b['tutar']:.0f} TL | İd:`{b['iddaa_o']:.2f}` Gl:`{b['global_o']:.2f}` | **{b['durum']}**{cs}")
            if b["durum"] == "Bekliyor":
                c1, c2 = st.columns(2)
                if c1.button("✅ Kazandı", key=f"wv32_{i}"): b["durum"] = "Kazandı"; save_kasa(kasa); st.rerun()
                if c2.button("❌ Kaybetti", key=f"lv32_{i}"): b["durum"] = "Kaybetti"; save_kasa(kasa); st.rerun()

    st.divider()
    d1, d2 = st.columns(2)
    d1.download_button("📥 V3 Yedek (JSON)", data=json.dumps(kasa, ensure_ascii=False, indent=2), file_name="sanal_kasa_v3_yedek.json", use_container_width=True)
    adf = pd.DataFrame(kasa.get("iddaa_arsiv", []))
    d2.download_button(f"📊 İddaa Arşivi ({len(adf)} CSV)", data=adf.to_csv(index=False) if len(adf) else "ts_tr,mac,pazar\n", file_name="iddaa_fiyat_arsivi.csv", use_container_width=True)
    yuk = st.file_uploader("📤 Yedeği Geri Yükle", type=["json"])
    if yuk is not None:
        try: save_kasa(json.load(yuk)); st.success("Yüklendi!"); st.rerun()
        except Exception: st.error("Okunamadı.")
