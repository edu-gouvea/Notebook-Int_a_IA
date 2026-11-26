"""Funções auxiliares do trabalho CGMacros (Introdução à IA - UFPB).

Tudo que é reaproveitado em mais de uma seção do notebook fica aqui, para
que o notebook mostre o raciocínio e não fique poluído com detalhes de I/O.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

RANDOM_STATE = 42
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw", "CGMacros")

# Lacuna máxima (em minutos) entre duas leituras REAIS de um sensor para que a
# interpolação que já vem no CSV seja aceita. Acima disso, os minutos internos
# da lacuna viram NaN (não inventamos horas de dado).
MAX_GAP_MIN = {"libre": 45, "dexcom": 30}

MEAL_TYPE_MAP = {
    "breakfast": "cafe", "lunch": "almoco", "dinner": "jantar",
    "snack": "lanche", "snacks": "lanche", "snack 1": "lanche",
}
MACROS = ["calorias", "carbo", "proteina", "gordura", "fibra"]


# --------------------------------------------------------------------------
# Descoberta de arquivos
# --------------------------------------------------------------------------
def list_participants(raw_dir: str = RAW_DIR) -> list[int]:
    """IDs que realmente têm pasta com CSV (robusto a CGMacros/CGMMacros)."""
    ids = set()
    for path in glob.glob(os.path.join(raw_dir, "*", "*.csv")):
        m = re.search(r"CGM+acros-(\d{3})", os.path.basename(path), flags=re.I)
        if m:
            ids.add(int(m.group(1)))
    return sorted(ids)


def _find_csv(pid: int, raw_dir: str = RAW_DIR) -> str:
    pattern = re.compile(rf"CGM+acros-0*{pid}\.csv$", flags=re.I)
    for path in glob.glob(os.path.join(raw_dir, "*", "*.csv")):
        if pattern.search(os.path.basename(path)):
            return path
    raise FileNotFoundError(f"CSV do participante {pid} não encontrado em {raw_dir}")


# --------------------------------------------------------------------------
# Sensores
# --------------------------------------------------------------------------
def _real_reading_mask(values: pd.Series, ts: pd.Series, max_gap_min: float) -> tuple[pd.Series, pd.Series]:
    """Recupera onde estavam as leituras reais de um CGM já interpolado a 1 min.

    O CSV traz o Libre (15 min) e o Dexcom (5 min) interpolados linearmente
    para uma grade de 1 minuto. Numa reta, a segunda diferença é zero; logo,
    os pontos onde a segunda diferença é diferente de zero são "quebras" da
    reta, isto é, leituras reais. Devolve (is_real, valid): valid é falso nos
    minutos internos de lacunas maiores que ``max_gap_min``.
    """
    v = values.to_numpy(dtype=float)
    n = len(v)
    is_real = np.zeros(n, dtype=bool)
    ok = ~np.isnan(v)
    d2 = np.full(n, np.nan)
    d2[1:-1] = v[2:] - 2 * v[1:-1] + v[:-2]
    is_real[1:-1] = np.abs(d2[1:-1]) > 1e-6
    # bordas dos trechos com dado também são leituras reais
    is_real |= ok & ~np.roll(ok, 1)
    is_real |= ok & ~np.roll(ok, -1)
    is_real[0] = ok[0]
    is_real[-1] = ok[-1]
    is_real &= ok

    valid = ok.copy()
    t = ts.to_numpy()
    idx = np.flatnonzero(is_real)
    if len(idx) > 1:
        gaps = (t[idx[1:]] - t[idx[:-1]]) / np.timedelta64(1, "m")
        for a, b, g in zip(idx[:-1], idx[1:], gaps):
            if g > max_gap_min:
                valid[a + 1:b] = False
    return pd.Series(is_real, index=values.index), pd.Series(valid, index=values.index)


def _activity_to_mets(d: pd.DataFrame) -> tuple[pd.Series, str]:
    """Harmoniza a atividade física em METs reais.

    - Arquivos com coluna METs: o Fitbit exporta METs x 10 (repouso = 10).
    - Arquivos com 'Intensity' (0-3) em vez de METs: as calorias de atividade
      do Fitbit são exatamente proporcionais aos METs (correlação 0,9999 nos
      arquivos que têm as duas colunas; razão kcal/MET constante por pessoa).
      Então METs = kcal_min / kcal_repouso, com kcal_repouso = menor valor
      observado (que corresponde a 1 MET).
    - Arquivo só com passos (Steps): sem METs.
    """
    if "METs" in d:
        return d["METs"] / 10.0, "METs"
    if "Calories (Activity)" in d:
        cal = d["Calories (Activity)"]
        rest = cal[cal > 0].min()
        return cal / rest, "reconstruido_kcal"
    return pd.Series(np.nan, index=d.index), "ausente"


def load_participant(pid: int, raw_dir: str = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega um participante e devolve (sinais_1min, refeicoes).

    sinais_1min: grade de 1 minuto com glicose (Libre/Dexcom, já com lacunas
    longas mascaradas), HR, METs harmonizados e índice de dia relativo.
    refeicoes: uma linha por registro de refeição, com macros e tipo
    padronizados.
    """
    d = pd.read_csv(_find_csv(pid, raw_dir))
    d.columns = [c.strip() for c in d.columns]
    d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")])
    d["timestamp"] = pd.to_datetime(d["Timestamp"])
    d = d.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    # Reindexa para grade completa de 1 min (participantes 7 e 18 têm buracos
    # de linhas inteiras no arquivo).
    full = pd.date_range(d["timestamp"].min(), d["timestamp"].max(), freq="1min")
    d = d.set_index("timestamp").reindex(full).rename_axis("timestamp").reset_index()

    sig = pd.DataFrame({"timestamp": d["timestamp"]})
    for col, key in [("Libre GL", "libre"), ("Dexcom GL", "dexcom")]:
        raw = d[col] if col in d else pd.Series(np.nan, index=d.index)
        is_real, valid = _real_reading_mask(raw, d["timestamp"], MAX_GAP_MIN[key])
        sig[f"{key}_raw"] = raw
        sig[f"{key}_real"] = is_real
        sig[key] = raw.where(valid)
    sig["hr"] = d["HR"] if "HR" in d else np.nan
    sig["mets"], mets_src = _activity_to_mets(d)
    sig["steps"] = d["Steps"] if "Steps" in d else np.nan

    # Dia relativo: dia 0 = data civil da instalação (parcial); D1 = primeiro
    # dia civil completo (meia-noite a meia-noite).
    day0 = sig["timestamp"].min().normalize()
    sig["day_index"] = (sig["timestamp"].dt.normalize() - day0).dt.days
    sig["minuto_do_dia"] = sig["timestamp"].dt.hour * 60 + sig["timestamp"].dt.minute
    sig.insert(0, "participant_id", pid)
    sig.attrs["mets_source"] = mets_src

    # ---- refeições
    m = d[d["Meal Type"].notna()].copy() if "Meal Type" in d else d.iloc[:0].copy()
    meals = pd.DataFrame({
        "participant_id": pid,
        "timestamp": m["timestamp"],
        "tipo_original": m["Meal Type"].astype(str).str.strip(),
        "tipo": m["Meal Type"].astype(str).str.strip().str.lower().map(MEAL_TYPE_MAP),
        "calorias": m.get("Calories"),
        "carbo": m.get("Carbs"),
        "proteina": m.get("Protein"),
        "gordura": m.get("Fat"),
        "fibra": m.get("Fiber"),
        "qtd_consumida": m["Amount Consumed"] if "Amount Consumed" in m else np.nan,
        "foto": m.get("Image path"),
    }).reset_index(drop=True)
    meals["day_index"] = (meals["timestamp"].dt.normalize() - day0).dt.days
    return sig, meals


def load_all(raw_dir: str = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sigs, meals, src = [], [], {}
    for pid in list_participants(raw_dir):
        s, m = load_participant(pid, raw_dir)
        src[pid] = s.attrs["mets_source"]
        sigs.append(s)
        meals.append(m)
    return pd.concat(sigs, ignore_index=True), pd.concat(meals, ignore_index=True), src


# --------------------------------------------------------------------------
# Limpeza de refeições
# --------------------------------------------------------------------------
def clean_meals(meals: pd.DataFrame, merge_window_min: int = 10) -> tuple[pd.DataFrame, dict]:
    """Remove duplicatas e registros vazios e junta itens de uma mesma refeição.

    Retorna (eventos, log) onde cada evento é uma ocasião alimentar.
    """
    log = {"registros_iniciais": len(meals)}
    m = meals.copy()
    for c in MACROS:
        m[c] = pd.to_numeric(m[c], errors="coerce")

    dup = m.duplicated(["participant_id", "timestamp"] + MACROS)
    log["duplicatas_exatas"] = int(dup.sum())
    m = m[~dup]

    vazio = m[MACROS].fillna(0).sum(axis=1) == 0
    log["macros_todos_zero"] = int(vazio.sum())
    m = m[~vazio]

    # Fibra impossível: maior que o carboidrato total (no rótulo americano a
    # fibra faz parte do carboidrato) ou acima de 60 g numa refeição. São
    # erros de digitação (valores de 1000-2800 g); viram NaN.
    fibra_ruim = (m["fibra"] > m["carbo"]) | (m["fibra"] > 60)
    log["fibra_invalida_para_nan"] = int(fibra_ruim.sum())
    m.loc[fibra_ruim, "fibra"] = np.nan

    # Checagem de Atwater: 4*carbo + 4*proteína + 9*gordura deveria ficar
    # perto das calorias declaradas. Só marcamos, não corrigimos.
    kcal = 4 * m["carbo"].fillna(0) + 4 * m["proteina"].fillna(0) + 9 * m["gordura"].fillna(0)
    razao = kcal / m["calorias"].where(m["calorias"] > 50)
    m["macro_inconsistente"] = ~razao.between(0.5, 2.0) & razao.notna()
    log["macro_inconsistente_marcado"] = int(m["macro_inconsistente"].sum())

    sem_tipo = m["tipo"].isna()
    log["sem_tipo_reconhecido"] = int(sem_tipo.sum())
    m.loc[sem_tipo, "tipo"] = "lanche"

    # registros a menos de `merge_window_min` minutos do anterior da mesma
    # pessoa = itens fotografados separadamente da mesma refeição
    m = m.sort_values(["participant_id", "timestamp"]).reset_index(drop=True)
    novo = m.groupby("participant_id")["timestamp"].diff().dt.total_seconds().div(60)
    m["evento"] = (novo.isna() | (novo > merge_window_min)).cumsum()
    prio = {"jantar": 3, "almoco": 2, "cafe": 1, "lanche": 0}
    m["_prio"] = m["tipo"].map(prio)
    agg = {c: "sum" for c in MACROS}
    agg["fibra"] = lambda s: s.sum(min_count=1)  # NaN se nenhum item tem fibra válida
    agg.update({"participant_id": "first", "timestamp": "first", "day_index": "first",
                "foto": "count", "macro_inconsistente": "any"})
    ev = m.groupby("evento").agg(agg)
    ev["n_itens"] = m.groupby("evento").size()
    # tipo do evento = tipo de maior prioridade entre os itens
    ev["tipo"] = m.loc[m.groupby("evento")["_prio"].idxmax(), ["evento", "tipo"]].set_index("evento")["tipo"]
    ev = ev.rename(columns={"foto": "n_fotos"}).reset_index(drop=True)
    log["itens_agrupados"] = int(len(m) - len(ev))
    log["eventos_finais"] = len(ev)
    return ev, log


# --------------------------------------------------------------------------
# Dados complementares
# --------------------------------------------------------------------------
def load_bio(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    b = pd.read_csv(os.path.join(raw_dir, "bio.csv"))
    b.columns = [c.strip() for c in b.columns]
    # As três colunas 'Time (t)' viram nomes duplicados; renomeamos por posição.
    cols = list(b.columns)
    t_idx = [i for i, c in enumerate(cols) if c.startswith("Time (t)")]
    for k, i in enumerate(t_idx, start=1):
        cols[i] = f"hora_ponta_dedo_{k}"
    b.columns = cols
    b = b.rename(columns={
        "subject": "participant_id", "Age": "idade", "Gender": "sexo", "BMI": "imc",
        "Body weight": "peso_lb", "Height": "altura_pol", "Self-identify": "etnia",
        "A1c PDL (Lab)": "hba1c", "Fasting GLU - PDL (Lab)": "glicose_jejum_lab",
        "Insulin": "insulina_jejum", "Triglycerides": "triglicerideos",
        "Cholesterol": "colesterol", "HDL": "hdl", "Non HDL": "nao_hdl",
        "LDL (Cal)": "ldl", "VLDL (Cal)": "vldl", "Cho/HDL Ratio": "col_hdl",
        "Collection time PDL (Lab)": "hora_coleta_lab",
        "#1 Contour Fingerstick GLU": "ponta_dedo_1",
        "#2 Contour Fingerstick GLU": "ponta_dedo_2",
        "#3 Contour Fingerstick GLU": "ponta_dedo_3",
    })
    # O dicionário de dados marca LDL = 800 e VLDL = 400 como erro de cálculo
    # (Friedewald inválido com triglicerídeos > 400); a razão col/HDL = 400 é
    # o mesmo código, no mesmo participante.
    b.loc[b["ldl"] >= 800, "ldl"] = np.nan
    b.loc[b["vldl"] >= 400, "vldl"] = np.nan
    b.loc[b["col_hdl"] >= 400, "col_hdl"] = np.nan
    b["peso_kg"] = b["peso_lb"] * 0.453592
    b["altura_cm"] = b["altura_pol"] * 2.54
    # Grupo clínico pelos cortes da ADA para HbA1c (o bio.csv não traz o grupo)
    b["grupo"] = pd.cut(b["hba1c"], [0, 5.7, 6.5, 99], right=False,
                        labels=["saudavel", "pre_diabetes", "dm2"])
    return b


def load_gut(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    g = pd.read_csv(os.path.join(raw_dir, "gut_health_test.csv"), encoding="utf-8-sig")
    return g.rename(columns={"subject": "participant_id"})


def load_microbes(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(raw_dir, "microbes.csv"), encoding="utf-8-sig")
    m.columns = [c.strip() for c in m.columns]
    return m.rename(columns={"subject": "participant_id"})


# --------------------------------------------------------------------------
# Inventário
# --------------------------------------------------------------------------
def daily_coverage(sig: pd.DataFrame, meals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cobertura (% dos 1440 min do dia) de cada sensor por participante x dia."""
    g = sig.groupby(["participant_id", "day_index"])
    cov = pd.DataFrame({
        "libre": g["libre"].apply(lambda s: s.notna().sum() / 1440),
        "dexcom": g["dexcom"].apply(lambda s: s.notna().sum() / 1440),
        "hr": g["hr"].apply(lambda s: s.notna().sum() / 1440),
        "mets": g["mets"].apply(lambda s: s.notna().sum() / 1440),
        "minutos_no_arquivo": g["timestamp"].size(),
    })
    if meals is not None:
        n = meals.groupby(["participant_id", "day_index"]).size()
        cov["refeicoes"] = n.reindex(cov.index).fillna(0).astype(int)
    return cov.reset_index()


OFFSETS = np.arange(-30, 181, 5)  # minutos relativos à refeição


def postprandial(cgm5: pd.DataFrame, meals: pd.DataFrame,
                 iauc_horizon: int = 120, min_cov: float = 0.8) -> tuple[pd.DataFrame, np.ndarray]:
    """Extrai a curva de glicose de -30 a +180 min em torno de cada refeição.

    Retorna (tabela, curvas): uma linha por refeição com baseline, iAUC de
    2 h, pico incremental, tempo até o pico, METs pós-refeição, tendência
    pré-refeição, etc.; e a matriz de curvas incrementais (refeição x OFFSETS).
    """
    rows, curves = [], []
    by_pid = {p: g.set_index("timestamp") for p, g in cgm5.groupby("participant_id")}
    meals = meals.sort_values(["participant_id", "timestamp"])
    for pid, mp in meals.groupby("participant_id"):
        if pid not in by_pid:
            continue
        g = by_pid[pid]
        times = mp["timestamp"].to_numpy()
        for _, m in mp.iterrows():
            t0 = m["timestamp"].floor("5min")
            idx = t0 + pd.to_timedelta(OFFSETS, unit="m")
            w = g.reindex(idx)
            glu = w["glicose"].to_numpy()
            base_vals = glu[(OFFSETS >= -15) & (OFFSETS <= 0)]
            post = (OFFSETS >= 0) & (OFFSETS <= iauc_horizon)
            cov = np.isfinite(glu[post]).mean()
            base = np.nanmean(base_vals) if np.isfinite(base_vals).any() else np.nan
            inc = glu - base
            ok = np.isfinite(base) and cov >= min_cov
            if ok:
                y = pd.Series(inc[post]).interpolate(limit_direction="both").to_numpy()
                iauc = np.trapezoid(np.clip(y, 0, None), dx=5)
                k = int(np.nanargmax(y))
                pico, t_pico = y[k], OFFSETS[post][k]
            else:
                iauc = pico = t_pico = np.nan
            # outras refeições perto desta (confusão de sobreposição)
            dt = (times - m["timestamp"].to_datetime64()) / np.timedelta64(1, "m")
            outras = mp[(dt != 0) & (dt > -60) & (dt <= iauc_horizon)]
            pre = (OFFSETS >= -30) & (OFFSETS <= 0)
            pre_ok = np.isfinite(glu[pre])
            tendencia = (np.polyfit(OFFSETS[pre][pre_ok], glu[pre][pre_ok], 1)[0] * 30
                         if pre_ok.sum() >= 4 else np.nan)
            mets = w["mets"].to_numpy()
            rows.append({
                "participant_id": pid, "timestamp": m["timestamp"], "day_index": m["day_index"],
                "tipo": m["tipo"], **{c: m[c] for c in MACROS},
                "macro_inconsistente": m.get("macro_inconsistente", False),
                "hora": m["timestamp"].hour + m["timestamp"].minute / 60,
                "glicose_pre": base, "tendencia_pre_30min": tendencia,
                "iauc_2h": iauc, "pico_inc": pico, "t_pico": t_pico, "cobertura_2h": cov,
                "mets_pos_60": np.nanmean(mets[(OFFSETS > 0) & (OFFSETS <= 60)]),
                "isolada": outras.empty, "carbo_outras_2h": outras["carbo"].sum(),
                "valida": ok,
            })
            curves.append(inc)
    return pd.DataFrame(rows), np.vstack(curves)


def display_scores(scores):
    """Mesma função usada em aula (DataCentric, Passo 6)."""
    print("Scores:", np.round(scores, 3))
    print("Mean:", scores.mean())
    print("Standard deviation:", scores.std())


# --------------------------------------------------------------------------
# Métricas de CGM (Etapa 4)
# --------------------------------------------------------------------------
def mage(g: np.ndarray) -> float:
    """MAGE simplificado: média das excursões (pico->vale) maiores que 1 DP do dia."""
    g = pd.Series(g).interpolate(limit=6).dropna().rolling(3, center=True, min_periods=1).mean().to_numpy()
    if len(g) < 24:
        return np.nan
    sd = g.std()
    d = np.sign(np.diff(g))
    d[d == 0] = 1
    ext = np.flatnonzero(np.diff(d) != 0) + 1
    pts = np.r_[g[0], g[ext], g[-1]]
    amp = np.abs(np.diff(pts))
    amp = amp[amp > sd]
    return float(amp.mean()) if len(amp) else 0.0


def metricas_dia(g: pd.DataFrame) -> pd.Series:
    """Métricas de um dia de CGM (grade de 5 min, colunas glicose/minuto_do_dia/hr/mets)."""
    x = g["glicose"]
    v = x.dropna()
    m = g["minuto_do_dia"]
    hr_noite = g.loc[m < 360, "hr"].dropna()
    mets = g["mets"]
    acordado = m.between(7 * 60, 23 * 60 - 1)
    return pd.Series({
        "cobertura": x.notna().mean(),
        "media": v.mean(), "dp": v.std(), "cv": v.std() / v.mean(),
        "tir_70_140": v.between(70, 140).mean(), "tir_70_180": v.between(70, 180).mean(),
        "tar_180": (v > 180).mean(), "mage": mage(x.to_numpy()),
        "jejum_3_6h": x[m.between(180, 359)].mean(),
        "alvorecer": x[m.between(300, 419)].mean() - x[m.between(120, 239)].mean(),
        "noturna_0_6h": x[m < 360].mean(),
        "hr_repouso": np.percentile(hr_noite, 5) if len(hr_noite) > 12 else np.nan,
        "mets_medio": mets.mean(),
        "min_ativos": (mets >= 3).sum() * 5,
        "min_sedentarios": ((mets < 1.5) & acordado).sum() * 5,
    })


# --------------------------------------------------------------------------
# Atributos de refeição e comportamento diário
# --------------------------------------------------------------------------
def atributos_refeicao(df: pd.DataFrame) -> pd.DataFrame:
    """Combinações de macros (Passo 3 da aula aplicado às refeições)."""
    d = df.copy()
    d["carbo_liq"] = (d["carbo"] - d["fibra"]).clip(lower=0)
    d["razao_carbo_fibra"] = d["carbo"] / (d["fibra"] + 1)
    d["razao_protgord_carbo"] = (d["proteina"] + d["gordura"]) / (d["carbo"] + 1)
    d["frac_kcal_carbo"] = (4 * d["carbo"] / d["calorias"].where(d["calorias"] > 0)).clip(upper=1)
    d["manha"] = (d["hora"] < 11).astype(int)
    d["noite"] = (d["hora"] >= 18).astype(int)
    return d


def comportamento_dia(meals_dia: pd.DataFrame, mets_medio: float, min_ativos: float,
                      min_sedentarios: float, ultima_ref_ontem: float | None) -> dict:
    """Agregados de comportamento de UM dia, a partir de suas refeições e atividade.

    A mesma função é usada para dias observados e para os planos do
    recomendador, garantindo que o modelo veja atributos coerentes.
    `meals_dia` precisa das colunas tipo, hora, macros e mets_pos_60.
    """
    r = meals_dia
    tot = {c: r[c].sum() for c in MACROS}
    jant = r[r["tipo"] == "jantar"]
    principais = r[r["tipo"] != "lanche"]
    horas = np.sort(r["hora"].to_numpy())
    primeira = horas[0] if len(horas) else np.nan
    return {
        "carbo": tot["carbo"], "calorias": tot["calorias"], "proteina": tot["proteina"],
        "gordura": tot["gordura"], "fibra": tot["fibra"],
        "carbo_liq": max(tot["carbo"] - tot["fibra"], 0),
        "frac_kcal_carbo": 4 * tot["carbo"] / tot["calorias"] if tot["calorias"] > 0 else np.nan,
        "carbo_jantar": jant["carbo"].sum(),
        "frac_carbo_jantar": jant["carbo"].sum() / tot["carbo"] if tot["carbo"] > 0 else np.nan,
        "hora_jantar": jant["hora"].max() if len(jant) else np.nan,
        "jantar_tardio": float(len(jant) > 0 and jant["hora"].max() >= 20),
        "carbo_lanches": r.loc[r["tipo"] == "lanche", "carbo"].sum(),
        "n_refeicoes": len(r),
        "intervalo_medio_h": np.diff(horas).mean() if len(horas) > 1 else np.nan,
        "jejum_noturno_h": (24 - ultima_ref_ontem + primeira) if ultima_ref_ontem is not None
                           and np.isfinite(ultima_ref_ontem) else np.nan,
        "mets_pos_refeicao": principais["mets_pos_60"].mean(),
        "mets_medio": mets_medio, "min_ativos": min_ativos, "min_sedentarios": min_sedentarios,
        "dieta_suspeita": float(len(r) < 2 or tot["calorias"] < 800),
    }


# --------------------------------------------------------------------------
# Assinatura glicêmica personalizada (Bayes empírico)
# --------------------------------------------------------------------------
SIG_X = ["carbo", "fibra", "proteina", "gordura", "manha"]


def coef_populacional(pp_treino: pd.DataFrame) -> np.ndarray:
    """Coeficientes iAUC ~ SIG_X com efeito fixo de participante (dentro da pessoa)."""
    d = pp_treino.dropna(subset=SIG_X + ["iauc_2h"])
    X = d[SIG_X].astype(float)
    Xc = X - X.groupby(d["participant_id"]).transform("mean")
    yc = d["iauc_2h"] - d.groupby("participant_id")["iauc_2h"].transform("mean")
    b, *_ = np.linalg.lstsq(Xc.to_numpy(), yc.to_numpy(), rcond=None)
    return b


def assinatura(pp_hist: pd.DataFrame, b_pop: np.ndarray, lam: float, escala: np.ndarray,
               ref_padrao: pd.Series | None = None) -> dict:
    """Assinatura glicêmica de uma pessoa a partir das refeições do histórico.

    Regressão iAUC ~ SIG_X encolhida em direção aos coeficientes da população:
    min ||y - a - Xb||² + lam * ||(b - b_pop) * escala||². Com poucas refeições
    o resultado fica perto da população; com muitas, fica perto da pessoa.
    """
    d = pp_hist.dropna(subset=SIG_X + ["iauc_2h"])
    out = {}
    if len(d) >= 3:
        X = d[SIG_X].to_numpy(float)
        Xc = X - X.mean(axis=0)
        yc = d["iauc_2h"].to_numpy() - d["iauc_2h"].mean()
        P = lam * np.diag(escala ** 2)
        b = np.linalg.solve(Xc.T @ Xc + P, Xc.T @ yc + P @ b_pop)
    else:
        b = b_pop.copy()
    for k, nome in enumerate(["sens_carbo", "efeito_fibra", "efeito_proteina", "efeito_gordura", "efeito_manha"]):
        out[nome] = b[k]
    c20 = d[d["carbo"] >= 20]
    out["iauc_por_g_mediano"] = (c20["iauc_2h"] / c20["carbo"]).median() if len(c20) else np.nan
    out["pico_medio"] = d["pico_inc"].mean() if len(d) else np.nan
    out["t_pico_medio"] = d["t_pico"].mean() if len(d) else np.nan
    out["t_retorno_medio"] = d["t_retorno"].mean() if "t_retorno" in d and len(d) else np.nan
    # fator de resposta: quanto a pessoa sobe nas refeições padronizadas,
    # comparado com a mediana das outras pessoas para a MESMA refeição
    if ref_padrao is not None and "assinatura" in d:
        p = d[d["assinatura"].isin(ref_padrao.index)]
        out["fator_resposta"] = (np.log((p["iauc_2h"] + 200) / (ref_padrao.loc[p["assinatura"]].to_numpy() + 200)).mean()
                                 if len(p) else np.nan)
    return out


def tempo_retorno(curvas: np.ndarray, pico_idx: np.ndarray | None = None) -> np.ndarray:
    """Minutos até a curva incremental voltar a <20% do pico (180 se não voltar)."""
    off = OFFSETS
    post = off >= 0
    res = np.full(len(curvas), np.nan)
    for i, c in enumerate(curvas):
        y = c[post]
        if not np.isfinite(y).any():
            continue
        k = int(np.nanargmax(y))
        pk = y[k]
        if pk <= 5:
            res[i] = 0.0
            continue
        depois = np.flatnonzero((np.arange(len(y)) > k) & (y < 0.2 * pk))
        res[i] = off[post][depois[0]] if len(depois) else 180.0
    return res
