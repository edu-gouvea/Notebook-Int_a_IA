# ===================== SEÇÕES 9, 10 e 11 — RECOMENDADOR, AVALIAÇÃO, CONCLUSÃO =====================
T = {}
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "part5_textos.py")).read())

md(T["s9"])
code(r"""
# Modelos que NÃO viram cada participante: fold de validação cruzada (treino) ou modelo final (teste)
modelo_h_de = {}
for tr_i, va_i in folds_dia:
    m = mk_h().fit(dia_tr.loc[tr_i, CTX], y_tr[tr_i])
    modelo_h_de.update({p: m for p in dia_tr.loc[va_i, "participant_id"].unique()})
modelo_h_de.update({p: modelo_h for p in teste_ids})
contexto = pd.concat([dia_tr, dia_te]).drop_duplicates("participant_id").set_index("participant_id")[CTX]
# Escala "típica" de cada atributo de comportamento (desvio padrão no treino) para medir distância ao histórico
ESC_D = dia_tr[[c for c in BEHAV if c.startswith("d_")]].std()
DIST_COLS = ["d_carbo", "d_calorias", "d_proteina", "d_gordura", "d_fibra", "d_hora_jantar", "d_mets_medio", "d_n_refeicoes"]
print("Modelos de contexto por participante:", len(modelo_h_de))
""")

code(r"""
CAFES = ref19[ref19.padronizada & (ref19.tipo == "cafe")].groupby("assinatura")[utils.MACROS].first()
ALMOCOS = ref19[ref19.padronizada & (ref19.tipo == "almoco")].groupby("assinatura")[utils.MACROS].first()

def cardapio_pessoal(p):
    # Monta o espaço de ações realistas da pessoa a partir do que ELA já comeu no D1-6
    h = pp[(pp.participant_id == p) & pp.day_index.between(1, 6)]
    hora_tipo = h.groupby("tipo").hora.median()
    glic_pre = h.groupby("tipo").glicose_pre.median()
    mets_pos = h.loc[h.tipo != "lanche", "mets_pos_60"].dropna()
    met_normal = mets_pos.median() if len(mets_pos) else 1.5
    met_ativo = np.nanpercentile(mets_pos, 90) if len(mets_pos) else met_normal  # nível que a própria pessoa já atingiu
    linhas = []
    for a, r in CAFES.iterrows():
        linhas.append({"tipo": "cafe", "descricao": "café padronizado", **r.to_dict(), "hora": hora_tipo.get("cafe", 8.0)})
    for a, r in ALMOCOS.iterrows():
        linhas.append({"tipo": "almoco", "descricao": "almoço padronizado", **r.to_dict(), "hora": hora_tipo.get("almoco", 12.5)})
    jant = h[(h.tipo == "jantar") & (h.calorias >= 150) & ~h.macro_inconsistente]
    hj = hora_tipo.get("jantar", 19.0)
    for _, r in jant.iterrows():
        base = {c: r[c] for c in utils.MACROS}
        variantes = [("seu jantar do D{:.0f}".format(r.day_index), base)]
        troca = dict(base); troca["proteina"] += 0.3 * base["carbo"]; troca["carbo"] *= 0.7
        variantes.append(("seu jantar do D{:.0f}, trocando 30% do carboidrato por proteína".format(r.day_index), troca))
        salada = dict(base); salada["fibra"] += 6; salada["carbo"] += 8; salada["calorias"] += 45
        variantes.append(("seu jantar do D{:.0f} + salada/legumes (+6 g de fibra)".format(r.day_index), salada))
        for desc, mac in variantes:
            linhas.append({"tipo": "jantar", "descricao": desc, **mac, "hora": hj})
            if hj > 19.5:
                linhas.append({"tipo": "jantar", "descricao": desc + ", jantando às 19h", **mac, "hora": 19.0})
    lan = h[(h.tipo == "lanche") & ~h.macro_inconsistente]
    for _, r in lan.iterrows():
        linhas.append({"tipo": "lanche", "descricao": "seu lanche do D{:.0f}".format(r.day_index),
                       **{c: r[c] for c in utils.MACROS}, "hora": hora_tipo.get("lanche", 16.0)})
    linhas.append({"tipo": "lanche", "descricao": "sem lanche", **{c: 0.0 for c in utils.MACROS}, "hora": np.nan})
    menu = pd.DataFrame(linhas)
    menu["glicose_pre"] = menu.tipo.map(glic_pre).fillna(h.glicose_pre.median())
    # Cenário de referência no MESMO formato dos planos: as refeições reais do D1-6, com entradas "de plano"
    hist_ref = h[[c for c in ["tipo", "hora", "day_index"] + utils.MACROS]].copy()
    hist_ref["descricao"] = np.where(h.padronizada.fillna(False), "padronizado", "historico")
    hist_ref["glicose_pre"] = hist_ref.tipo.map(glic_pre).fillna(h.glicose_pre.median())
    return menu, met_normal, met_ativo, hist_ref

def prever_refeicoes(p, menu, mets):
    # iAUC previsto pelo modelo de refeição (que não viu a pessoa) para cada item do cardápio, com um nível de METs pós-refeição
    X = menu.copy()
    X["mets_pos_60"] = mets; X["tendencia_pre_30min"] = 0.0; X["carbo_outras_2h"] = 0.0; X["isolada"] = 1
    X["padronizada"] = X.descricao.str.contains("padronizado").astype(int)
    X = utils.atributos_refeicao(X)
    for t_ in ordem:
        X[f"tipo_{t_}"] = (X.tipo == t_).astype(int)
    for c in SIG_COLS:
        X["sig_" + c] = sig.loc[p, c]
    for c in ["hba1c", "homa_ir", "imc", "idade", "grupo_ord"]:
        X[c] = estat.loc[p, c]
    pred = modelo_ref_de[p].predict(X[MEAL_X])
    return np.where(X.tipo.eq("lanche") & X.carbo.eq(0) & X.calorias.eq(0), 0.0, pred)
""")

code(r"""
class Planejador:
    # Avalia planos de 3 dias de forma vetorizada. Gene de cada dia: [café, almoço, jantar, lanche, caminhada]
    # caminhada: 0 = nenhuma, 1 = após o café, 2 = após o almoço, 3 = após o jantar
    def __init__(self, p):
        self.p = p
        self.menu, self.met_normal, self.met_ativo, hist_ref = cardapio_pessoal(p)
        ok = comp[(comp.participant_id == p) & comp.day_index.between(1, 6) & (comp.dieta_suspeita == 0)].day_index
        hist_ref = hist_ref[hist_ref.day_index.isin(ok)]
        hist_ref["iauc"] = prever_refeicoes(p, hist_ref, self.met_normal)
        self.ref_iauc = hist_ref.groupby("day_index").iauc.sum().mean()   # ΣiAUC típico de um dia do histórico
        self.h = float(modelo_h_de[p].predict(contexto.loc[[p], CTX])[0])  # parte de contexto (não muda com o plano)
        self.idx = {t_: np.flatnonzero(self.menu.tipo.to_numpy() == t_) for t_ in ordem}
        self.pred_normal = prever_refeicoes(p, self.menu, self.met_normal)
        self.pred_ativo = prever_refeicoes(p, self.menu, self.met_ativo)
        self.hc = hist_comp.loc[p]
        cd = comp.set_index(["participant_id", "day_index"])
        self.d6 = cd.loc[(p, 6)] if (p, 6) in cd.index else self.hc.rename(lambda c: c[3:])
        pdia = prev_dia.set_index(["participant_id", "day_index"]).pred_iauc_dia
        self.pred_d6 = pdia.get((p, 6), prev_hist.get(p, np.nan))
        self.hc_pred = prev_hist.get(p, np.nan)
        self.ult_d6 = pp[(pp.participant_id == p) & (pp.day_index == 6)].hora.max()
        self.n = [len(self.idx[t_]) for t_ in ordem]

    def _dia(self, g):
        # g: (n_individuos, 5) índices locais -> atributos de comportamento do dia (mesmas definições de comportamento_dia)
        M = self.menu
        rows = {t_: self.idx[t_][g[:, k]] for k, t_ in enumerate(ordem)}
        walk = g[:, 4]
        tot = {c: sum(M[c].to_numpy()[rows[t_]] for t_ in ordem) for c in utils.MACROS}
        hora = {t_: M.hora.to_numpy()[rows[t_]] for t_ in ordem}
        tem_lanche = ~np.isnan(hora["lanche"])
        mets_ref = {t_: np.where(walk == k + 1, self.met_ativo, self.met_normal) for k, t_ in enumerate(["cafe", "almoco", "jantar"])}
        iauc = sum(np.where(walk == k + 1, self.pred_ativo[rows[t_]], self.pred_normal[rows[t_]])
                   for k, t_ in enumerate(["cafe", "almoco", "jantar"])) + self.pred_normal[rows["lanche"]]
        H = np.column_stack([hora["cafe"], hora["almoco"], hora["jantar"], np.where(tem_lanche, hora["lanche"], np.nan)])
        n_ref = 3 + tem_lanche
        extra = np.where(walk > 0, (self.met_ativo - self.met_normal) * 60 / 1440, 0)
        f = {
            "carbo": tot["carbo"], "calorias": tot["calorias"], "proteina": tot["proteina"], "gordura": tot["gordura"],
            "fibra": tot["fibra"], "carbo_liq": np.maximum(tot["carbo"] - tot["fibra"], 0),
            "frac_kcal_carbo": 4 * tot["carbo"] / tot["calorias"],
            "carbo_jantar": M.carbo.to_numpy()[rows["jantar"]],
            "frac_carbo_jantar": M.carbo.to_numpy()[rows["jantar"]] / tot["carbo"],
            "hora_jantar": hora["jantar"], "jantar_tardio": (hora["jantar"] >= 20).astype(float),
            "carbo_lanches": M.carbo.to_numpy()[rows["lanche"]], "n_refeicoes": n_ref.astype(float),
            "intervalo_medio_h": (np.nanmax(H, axis=1) - np.nanmin(H, axis=1)) / (n_ref - 1),
            "mets_pos_refeicao": (mets_ref["cafe"] + mets_ref["almoco"] + mets_ref["jantar"]) / 3,
            "mets_medio": self.hc["hc_mets_medio"] + extra,
            "min_ativos": self.hc["hc_min_ativos"] + np.where((walk > 0) & (self.met_ativo >= 3), 30, 0),
            "min_sedentarios": self.hc["hc_min_sedentarios"] - np.where(walk > 0, 30, 0),
        }
        return f, iauc, np.nanmin(H, axis=1), np.nanmax(H, axis=1)

    def atributos(self, G):
        # G: (n, 3, 5) -> DataFrame com uma linha por (indivíduo, dia) pronto para o modelo do dia
        out = []
        ult_ontem = np.full(len(G), self.ult_d6); ontem = None
        for k, d in enumerate([7, 8, 9]):
            f, iauc, primeira, ultima = self._dia(G[:, k, :])
            X = pd.DataFrame({f"d_{c}": v - self.hc[f"hc_{c}"] for c, v in f.items()})
            X["d_jejum_noturno_h"] = 24 - ult_ontem + primeira - self.hc["hc_jejum_noturno_h"]
            if ontem is None:
                for c in ["carbo", "carbo_jantar", "hora_jantar", "mets_medio", "mets_pos_refeicao"]:
                    X[f"ontem_{c}"] = self.d6[c] - self.hc[f"hc_{c}"]
                X["ontem_pred_iauc"] = self.pred_d6 - self.hc_pred
            else:
                for c in ["carbo", "carbo_jantar", "hora_jantar", "mets_medio", "mets_pos_refeicao"]:
                    X[f"ontem_{c}"] = ontem[0][c] - self.hc[f"hc_{c}"]
                X["ontem_pred_iauc"] = ontem[1] - self.hc_pred
            X["d_pred_iauc"] = iauc - self.hc_pred
            X["dieta_suspeita"] = (f["calorias"] < 800).astype(float)
            X["dia_alvo"] = d; X["individuo"] = np.arange(len(G))
            X["_kcal"] = f["calorias"]; X["_prot"] = f["proteina"]; X["_iauc"] = iauc
            out.append(X); ontem = (f, iauc); ult_ontem = ultima
        return pd.concat(out, ignore_index=True)

    def prever(self, G):
        # Modelo de decisão: contexto + contribuição mecânica das refeições previstas (K_IAUC × ΔΣiAUC / 1440)
        A = self.atributos(G)
        A["y_prev"] = self.h + K_IAUC * (A["_iauc"] - self.ref_iauc) / 1440
        return A

    def referencia(self):
        # "Tudo como antes": comportamento igual à média do próprio D1-6 => só a parte de contexto
        return self.h

    def objetivo(self, G, lam=1.0, peso_d78=0.25):
        A = self.prever(G)
        y = A.pivot(index="individuo", columns="dia_alvo", values="y_prev")
        dist = ((A[DIST_COLS] / ESC_D[DIST_COLS]) ** 2).mean(axis=1).groupby(A.individuo).mean()
        kcal_ok = (A._kcal / self.hc["hc_calorias"]).between(0.85, 1.15)
        prot_ok = A._prot >= 0.9 * self.hc["hc_proteina"]
        viol = (~(kcal_ok & prot_ok)).groupby(A.individuo).sum()
        J = y[9] + peso_d78 * (y[7] + y[8]) + lam * dist + 50 * viol
        return J.to_numpy(), y, dist.to_numpy(), viol.to_numpy()
""")
md(T["s9_busca"])

code(r"""
def algoritmo_genetico(plan, pop=80, geracoes=40, p_mut=0.15, elite=4, seed=SEED, lam=1.0):
    rng = np.random.RandomState(seed)
    lim = np.array(plan.n + [4])  # nº de opções de cada gene
    P = np.stack([rng.randint(0, lim, size=(pop, 5)) for _ in range(3)], axis=1)
    hist_melhor = []
    for g in range(geracoes):
        J, *_ = plan.objetivo(P, lam=lam)
        ordem_i = np.argsort(J); P, J = P[ordem_i], J[ordem_i]
        hist_melhor.append(J[0])
        filhos = [P[:elite]]
        while sum(len(f) for f in filhos) < pop:
            # seleção por torneio
            a, b = [min(rng.randint(0, pop, 3)) for _ in range(2)]
            mask = rng.rand(3, 5) < 0.5                      # cruzamento uniforme
            filho = np.where(mask, P[a], P[b])
            mut = rng.rand(3, 5) < p_mut                     # mutação
            filho = np.where(mut, rng.randint(0, lim, size=(3, 5)), filho)
            filhos.append(filho[None])
        P = np.concatenate(filhos)[:pop]
    J, y, dist, viol = plan.objetivo(P, lam=lam)
    k = int(np.argmin(J))
    return P[k], {"J": J[k], "y": y.iloc[k], "dist": dist[k], "viol": viol[k], "convergencia": hist_melhor}

p_demo = teste_ids[0]
plan = Planejador(p_demo)
melhor, info = algoritmo_genetico(plan)
rng_ = np.random.RandomState(SEED)
aleat = np.stack([rng_.randint(0, np.array(plan.n + [4]), size=(3200, 5)) for _ in range(3)], axis=1)
J_a, *_ = plan.objetivo(aleat)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(info["convergencia"], lw=2, label="algoritmo genético (80 × 40 = 3.200 avaliações)")
ax.axhline(J_a.min(), color="#e76f51", ls="--", label="busca aleatória (3.200 planos)")
ax.set(xlabel="Geração", ylabel="Objetivo (menor = melhor)", title=f"Convergência da busca — participante {p_demo}"); ax.legend()
plt.show()
""")
md(T["s9_ga_resp"])

code(r"""
# Checagem de coerência: a versão vetorizada dos atributos reproduz utils.comportamento_dia
G = melhor[None]
A = plan.atributos(G)
f9 = A[A.dia_alvo == 9].iloc[0]
M = plan.menu; rows = [plan.idx[t_][melhor[2, k]] for k, t_ in enumerate(ordem)]
refs = M.loc[rows].copy(); refs = refs[~((refs.tipo == "lanche") & refs.hora.isna())]
refs["mets_pos_60"] = [plan.met_ativo if melhor[2, 4] == k + 1 else plan.met_normal for k in range(len(refs))]
ref_fn = utils.comportamento_dia(refs, 0, 0, 0, None)
for c in ["carbo", "calorias", "proteina", "carbo_jantar", "hora_jantar", "n_refeicoes", "intervalo_medio_h", "mets_pos_refeicao"]:
    assert abs((f9[f"d_{c}"] + plan.hc[f"hc_{c}"]) - ref_fn[c]) < 1e-6, c
print("ok: os atributos dos planos são idênticos aos calculados por utils.comportamento_dia")
""")

code(r"""
CAMINHADA = {0: None, 1: "café", 2: "almoço", 3: "jantar"}
def descreve(r):
    return f"{r.calorias:.0f} kcal · {r.carbo:.0f} g carbo · {r.proteina:.0f} g prot · {r.gordura:.0f} g gord · {r.fibra:.0f} g fibra"

def hhmm(h):
    return "—" if not np.isfinite(h) else f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"

def explicacao(plan, gene):
    # Ablação: troca cada decisão do D9 pela opção "de costume" e mede quanto a previsão piora
    base = plan.prever(gene[None]).query("dia_alvo == 9").y_prev.iloc[0]
    M = plan.menu
    def costume(t_):
        sub = M.loc[plan.idx[t_]]
        if t_ in ("cafe", "almoco"):
            proto = ref19[(ref19.day_index == 9) & (ref19.tipo == t_) & ref19.padronizada].assinatura.mode()
            alvo = CAFES if t_ == "cafe" else ALMOCOS
            if len(proto):
                mac = alvo.loc[proto[0]]
                return int(np.argmin(((sub[utils.MACROS] - mac) ** 2).sum(axis=1).to_numpy()))
        alvo_c = plan.hc["hc_carbo_jantar"] if t_ == "jantar" else plan.hc["hc_carbo_lanches"]
        so_orig = (~sub.descricao.str.contains("trocando|salada|19h")).to_numpy()
        dist = np.abs(sub.carbo.to_numpy() - alvo_c) + 1e6 * ~so_orig
        return int(np.argmin(dist))
    efeitos = {}
    for k, (t_, rot) in enumerate([("cafe", "a escolha do café"), ("almoco", "a escolha do almoço"),
                                   ("jantar", "o ajuste do jantar"), ("lanche", "o lanche")]):
        g2 = gene.copy(); g2[2, k] = costume(t_)
        efeitos[rot] = plan.prever(g2[None]).query("dia_alvo == 9").y_prev.iloc[0] - base
    g2 = gene.copy(); g2[2, 4] = 0
    efeitos["a caminhada após a refeição"] = plan.prever(g2[None]).query("dia_alvo == 9").y_prev.iloc[0] - base
    ef = pd.Series(efeitos).sort_values(ascending=False)
    ef = ef[ef > 0.05]
    if ef.empty:
        return "o plano fica muito próximo do seu comportamento habitual; nenhuma mudança isolada tem efeito previsto relevante.", ef
    partes = [f"{k} (≈ {v:.1f} mg/dL)" for k, v in ef.head(2).items()]
    frase = "para você, o que mais contribui para baixar a glicose do D9 é " + " e ".join(partes)
    if len(ef) > 2:
        frase += f"; as demais mudanças somam ≈ {ef.iloc[2:].sum():.1f} mg/dL"
    return frase + ".", ef

def recomendar(participant_id, lam=1.0, mostrar=True):
    p = participant_id
    plan = Planejador(p)
    gene, info = algoritmo_genetico(plan, lam=lam)
    ref = plan.referencia()
    base_hist = hist.loc[p, "h_media"]
    M = plan.menu
    linhas = []
    for k, d in enumerate([7, 8, 9]):
        for j, t_ in enumerate(ordem):
            r = M.loc[plan.idx[t_][gene[k, j]]]
            if t_ == "lanche" and r.descricao == "sem lanche":
                continue
            linhas.append({"Dia": f"D{d}", "Horário": hhmm(r.hora), "Refeição": nomes[t_], "O quê": r.descricao,
                           "Composição": descreve(r)})
        w = CAMINHADA[gene[k, 4]]
        linhas.append({"Dia": f"D{d}", "Horário": "", "Refeição": "Atividade",
                       "O quê": (f"caminhada leve de 30 min logo após o {w} (≈ {plan.met_ativo:.1f} METs, nível que você já atingiu)"
                                 if w else "manter a rotina de atividade"), "Composição": ""})
    tabela = pd.DataFrame(linhas)
    y9 = info["y"][9]
    frase, efeitos = explicacao(plan, gene)
    res = {"participante": p, "grupo": NOMES_GRUPO[grupo_de[p]], "media_D1_6": base_hist,
           "D9_referencia": base_hist + ref, "D9_plano": base_hist + y9, "reducao_prevista": ref - y9,
           "tabela": tabela, "explicacao": frase, "efeitos": efeitos, "gene": gene, "plan": plan, "distancia": info["dist"]}
    if mostrar:
        print(f"Participante {p} ({res['grupo']}) — glicose média no D1–6: {base_hist:.1f} mg/dL")
        print(f"  D9 previsto se tudo continuar como antes: {res['D9_referencia']:.1f} mg/dL")
        print(f"  D9 previsto seguindo o plano:              {res['D9_plano']:.1f} mg/dL  "
              f"(redução prevista de {res['reducao_prevista']:.1f} mg/dL)")
        print("  Por quê: " + frase)
        display(tabela.style.hide(axis="index"))
    return res
""")
md(T["s9_demo"])

code(r"""
demo = {}
for gk in CORES_GRUPO:
    p = [q for q in teste_ids if grupo_de[q] == gk][0]
    demo[gk] = p
print(demo)
_ = recomendar(demo["saudavel"])
""")
code(r"""
_ = recomendar(demo["pre_diabetes"])
""")
code(r"""
_ = recomendar(demo["dm2"])
""")
md(T["s9_demo_resp"])

# ----------------------------- avaliação -----------------------------
md(T["s10"])
code(r"""
import time
t0 = time.time()
recs = {}
for p in incluidos:
    recs[p] = recomendar(p, mostrar=False)
print(f"{len(recs)} planos gerados em {time.time() - t0:.0f} s")
aval = pd.DataFrame([{k: r[k] for k in ["participante", "grupo", "media_D1_6", "D9_referencia", "D9_plano", "reducao_prevista", "distancia"]}
                     for r in recs.values()]).set_index("participante")
aval["conjunto"] = np.where(aval.index.isin(teste_ids), "teste", "treino (fora da amostra)")
aval.groupby("grupo")[["reducao_prevista"]].describe().round(2)
""")

code(r"""
# Validação retrospectiva: quem, por acaso, se comportou mais parecido com o plano teve D9 melhor que o previsto?
real = pd.concat([dia_tr, dia_te]).set_index(["participant_id", "dia_alvo"])
linhas = []
for p, r in recs.items():
    plan = r["plan"]
    A_plano = plan.atributos(r["gene"][None]).set_index("dia_alvo")
    if (p, 9) not in real.index:
        continue
    dists = []
    for d in [7, 8, 9]:
        if (p, d) in real.index:
            dists.append((((real.loc[(p, d), DIST_COLS] - A_plano.loc[d, DIST_COLS]) / ESC_D[DIST_COLS]) ** 2).mean())
    ref = plan.referencia()
    linhas.append({"participante": p, "grupo": grupo_de[p], "distancia_ao_plano": np.sqrt(np.nanmean(dists)),
                   "surpresa_D9": real.loc[(p, 9), "y_delta"] - ref})
retro = pd.DataFrame(linhas)
rho = spearmanr(retro.distancia_ao_plano, retro.surpresa_D9)
fig, ax = plt.subplots(figsize=(7.5, 5))
for gk, cor in CORES_GRUPO.items():
    s = retro[retro.grupo == gk]
    ax.scatter(s.distancia_ao_plano, s.surpresa_D9, color=cor, s=45, label=NOMES_GRUPO[gk])
b = np.polyfit(retro.distancia_ao_plano, retro.surpresa_D9, 1); xs = np.linspace(retro.distancia_ao_plano.min(), retro.distancia_ao_plano.max(), 20)
ax.plot(xs, np.polyval(b, xs), "k--", lw=1)
ax.axhline(0, color="grey", lw=0.8)
ax.set(xlabel="Distância entre o que a pessoa fez no D7–9 e o plano recomendado",
       ylabel="D9 real − D9 previsto no cenário de referência (mg/dL)",
       title=f"Validação retrospectiva (Spearman ρ = {rho.correlation:.2f}, p = {rho.pvalue:.2f}, n = {len(retro)})")
ax.legend(); plt.show()
""")
md(T["s10_retro_resp"])

code(r"""
# Que tipo de recomendação o sistema faz? (coerência com a literatura)
estat_rec = []
for p, r in recs.items():
    plan, g = r["plan"], r["gene"]
    M = plan.menu
    for k in range(3):
        c = M.loc[plan.idx["cafe"][g[k, 0]]]; a = M.loc[plan.idx["almoco"][g[k, 1]]]
        j = M.loc[plan.idx["jantar"][g[k, 2]]]; l = M.loc[plan.idx["lanche"][g[k, 3]]]
        estat_rec.append({"participante": p, "grupo": grupo_de[p], "dia": k + 7,
                          "carbo_cafe": c.carbo, "prot_cafe": c.proteina, "carbo_almoco": a.carbo,
                          "jantar_troca_proteina": "trocando" in j.descricao, "jantar_salada": "salada" in j.descricao,
                          "jantar_mais_cedo": "19h" in j.descricao, "sem_lanche": l.descricao == "sem lanche",
                          "caminhada": CAMINHADA[g[k, 4]] or "nenhuma",
                          "delta_carbo_dia": (c.carbo + a.carbo + j.carbo + l.carbo) - plan.hc["hc_carbo"]})
estat_rec = pd.DataFrame(estat_rec)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
estat_rec.caminhada.value_counts(normalize=True).reindex(["nenhuma", "café", "almoço", "jantar"]).plot.bar(ax=axes[0], color="#2a9d8f")
axes[0].set(title="Caminhada recomendada (participante-dias)", ylabel="fração", xlabel="")
axes[0].tick_params(axis="x", rotation=0)
frac = estat_rec[["jantar_troca_proteina", "jantar_salada", "jantar_mais_cedo", "sem_lanche"]].mean()
frac.index = ["jantar: carbo→proteína", "jantar: + fibra", "jantar às 19h", "sem lanche"]
frac.plot.barh(ax=axes[1], color="#e9c46a"); axes[1].set(title="Ajustes de jantar e lanche", xlabel="fração dos dias")
sns.boxplot(data=estat_rec, x="grupo", y="carbo_cafe", order=list(CORES_GRUPO), palette=CORES_GRUPO, ax=axes[2])
axes[2].set_xticks(range(3)); axes[2].set_xticklabels([NOMES_GRUPO[k] for k in CORES_GRUPO])
axes[2].set(title="Carboidrato do café recomendado", xlabel="", ylabel="g")
plt.tight_layout(); plt.show()
print("Variação média do carboidrato diário em relação ao histórico (g):", estat_rec.delta_carbo_dia.mean().round(1))
print("Café recomendado mais frequente:", estat_rec.groupby(["carbo_cafe", "prot_cafe"]).size().sort_values(ascending=False).head(3).to_dict())
""")
md(T["s10_lit_resp"])

code(r"""
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.boxplot(data=aval.reset_index(), x="grupo", y="reducao_prevista", order=[NOMES_GRUPO[k] for k in CORES_GRUPO],
            palette=[CORES_GRUPO[k] for k in CORES_GRUPO], ax=ax)
sns.stripplot(data=aval.reset_index(), x="grupo", y="reducao_prevista", order=[NOMES_GRUPO[k] for k in CORES_GRUPO],
              color="k", size=4, ax=ax)
ax.set(xlabel="", ylabel="Redução prevista do D9 (mg/dL)", title="Ganho previsto do plano em relação ao cenário de referência")
plt.show()
print(aval.groupby("grupo").reducao_prevista.agg(["median", "mean", "max"]).round(2))
""")
md(T["s10_grupo_resp"])

md(T["s10_causal"])
md(T["s11"])
