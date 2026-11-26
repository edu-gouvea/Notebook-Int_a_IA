# ===================== SEÇÕES 5 e 6 — FORMULAÇÃO E ATRIBUTOS =====================
T = {}
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "part3_textos.py")).read())

md(T["s5"])
code(r"""
# Métricas diárias de CGM e atividade para todos os participantes (D1..D9)
diario = (cgm5[cgm5.day_index.between(1, 9)]
          .groupby(["participant_id", "day_index"]).apply(utils.metricas_dia).reset_index())
diario["valido"] = diario.cobertura >= 0.7
iauc_dia = pp[pp.valida].groupby(["participant_id", "day_index"]).iauc_2h.sum().rename("soma_iauc")
diario = diario.merge(iauc_dia.reset_index(), on=["participant_id", "day_index"], how="left")
diario.head()
""")

code(r"""
# Comparação das opções de alvo para o D9: previsibilidade pelo histórico e relação entre elas
dv = diario[diario.valido & diario.participant_id.isin(incluidos)]
opcoes = {"media": "Glicose média", "tir_70_140": "Tempo no alvo 70–140", "soma_iauc": "Soma dos iAUC do dia",
          "noturna_0_6h": "Glicose noturna (0–6h)"}
linhas = []
for col, nome in opcoes.items():
    h = dv[dv.day_index <= 6].groupby("participant_id")[col].mean()
    a = dv[dv.day_index == 9].set_index("participant_id")[col]
    j = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
    linhas.append({"alvo": nome, "r(histórico, D9)": j.h.corr(j.a),
                   "MAE do baseline / DP do D9": (j.a - j.h).abs().mean() / j.a.std(),
                   "r com a glicose média do D9": dv[dv.day_index == 9][[col, "media"]].corr().iloc[0, 1]})
pd.DataFrame(linhas).set_index("alvo").round(2)
""")
md(T["s5_alvo"])

md(T["s6"])
code(r"""
# Passo 2 da aula: o conjunto de teste é separado ANTES de criar atributos, estratificado por grupo clínico
from sklearn.model_selection import train_test_split
part_incl = inv.loc[inv.incluido, ["grupo"]].reset_index()
treino_ids, teste_ids = train_test_split(part_incl.participant_id, test_size=9, random_state=SEED,
                                         stratify=part_incl.grupo)
teste_ids = sorted(teste_ids)
treino_ids = sorted(set(ids) - set(teste_ids))  # os 3 excluídos do modelo do dia ainda ajudam no nível refeição
print("Teste:", teste_ids)
print(pd.Series([grupo_de[p] for p in teste_ids]).value_counts().rename(index=NOMES_GRUPO).to_string())
""")
md(T["s6_split"])

md(T["s61"])
code(r"""
COLS_CGM = ["media", "dp", "cv", "tir_70_140", "tir_70_180", "tar_180", "mage", "jejum_3_6h", "alvorecer",
            "noturna_0_6h", "hr_repouso"]
def historico(d):
    d = d[d.valido & d.day_index.between(1, 6)].sort_values("day_index")
    out = {f"h_{c}": d[c].mean() for c in COLS_CGM}
    if len(d) >= 3:
        out["h_tendencia"] = np.polyfit(d.day_index, d.media, 1)[0]
    w = d.day_index.to_numpy(float)
    out["h_media_ponderada"] = np.average(d.media, weights=w) if len(d) else np.nan
    out["h_ultimo_dia"] = d.media.iloc[-1] if len(d) else np.nan
    out["h_n_dias"] = len(d)
    return pd.Series(out)
hist = pd.DataFrame({p: historico(g) for p, g in diario.groupby("participant_id")}).T
hist.index.name = "participant_id"
hist.describe().T.round(2)
""")
md(T["s61_resp"])

md(T["s62"])
code(r"""
# Tabela de refeições com atributos combinados (Passo 3 aplicado às refeições)
pp["t_retorno"] = utils.tempo_retorno(curvas)
# fibra faltante (erros de digitação removidos na limpeza): mediana da pessoa para aquele tipo de refeição, senão 0
pp["fibra"] = pp.fibra.fillna(pp.groupby(["participant_id", "tipo"]).fibra.transform("median")).fillna(0)
pp = utils.atributos_refeicao(pp)
pp[["carbo_liq", "razao_carbo_fibra", "razao_protgord_carbo", "frac_kcal_carbo", "t_retorno"]].describe().round(2)
""")

md(T["s63"])
code(r"""
treino_hist = pp[pp.participant_id.isin(treino_ids) & pp.day_index.between(1, 6) & pp.valida & ~pp.macro_inconsistente]
B_POP = utils.coef_populacional(treino_hist)
ESCALA = treino_hist[utils.SIG_X].std().to_numpy()
LAMBDA = 10.0  # "a população vale 10 refeições" de evidência
ref_padrao = pp[pp.participant_id.isin(treino_ids) & pp.valida & pp.padronizada].groupby("assinatura").iauc_2h.median()
print("Coeficientes da população (iAUC por unidade):", dict(zip(utils.SIG_X, B_POP.round(1))))

base_sig = pp[pp.day_index.between(1, 6) & pp.valida & ~pp.macro_inconsistente]
sig = pd.DataFrame({p: utils.assinatura(g, B_POP, LAMBDA, ESCALA, ref_padrao)
                    for p, g in base_sig.groupby("participant_id")}).T
sig.index.name = "participant_id"
sig = sig.reindex(ids)
sig.join(bio.set_index("participant_id").grupo).groupby("grupo").median().rename(index=NOMES_GRUPO).round(2)
""")

code(r"""
# A assinatura do D1-6 prevê a resposta às refeições do D7-9 (que ela nunca viu)?
fut = pp[pp.day_index.between(7, 9) & pp.valida & (pp.carbo >= 20)]
fut = fut.assign(iauc_g=fut.iauc_2h / fut.carbo).groupby("participant_id").iauc_g.median().rename("iauc_g_D7_9")
val = sig.join(fut, how="inner").join(bio.set_index("participant_id")[["hba1c"]])
from scipy.stats import spearmanr
tab = pd.Series({c: spearmanr(val[c], val.iauc_g_D7_9, nan_policy="omit").correlation
                 for c in ["sens_carbo", "iauc_por_g_mediano", "fator_resposta", "pico_medio", "t_retorno_medio",
                           "efeito_manha", "hba1c"]}, name="Spearman com iAUC/g no D7–9")
print(tab.round(2).to_string())
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(val.fator_resposta, val.iauc_g_D7_9, c=[CORES_GRUPO[grupo_de[p]] for p in val.index], s=40)
ax.set(xlabel="Fator de resposta (calculado só com o D1–6)", ylabel="iAUC por g de carboidrato no D7–9",
       title="A assinatura do histórico prevê a resposta futura")
plt.show()
""")
md(T["s63_resp"])

code(r"""
# Assinatura "deixando a refeição de fora" para as refeições do D1-6 (usada no modelo de nível refeição)
loo = {}
for p, g in base_sig.groupby("participant_id"):
    for i in g.index:
        loo[i] = utils.assinatura(g.drop(index=i), B_POP, LAMBDA, ESCALA, ref_padrao)
SIG_COLS = list(sig.columns)
sig_ref = pd.DataFrame(loo).T.reindex(pp.index)
fora = sig_ref[SIG_COLS[0]].isna()
sig_ref.loc[fora, SIG_COLS] = sig.reindex(pp.loc[fora, "participant_id"])[SIG_COLS].to_numpy()
pp_sig = pp.join(sig_ref.add_prefix("sig_"))
print(f"{(~fora).sum()} refeições do D1–6 com assinatura LOO; {fora.sum()} demais com a assinatura completa do D1–6")
""")

md(T["s64"])
code(r"""
estat = bio.set_index("participant_id")[["idade", "imc", "hba1c", "glicose_jejum_lab", "insulina_jejum",
                                         "triglicerideos", "hdl", "sexo", "grupo"]].copy()
estat["homa_ir"] = estat.glicose_jejum_lab * estat.insulina_jejum / 405
estat["tg_hdl"] = estat.triglicerideos / estat.hdl
estat["sexo_M"] = (estat.sexo == "M").astype(int)
estat["grupo_ord"] = estat.grupo.map({"saudavel": 0, "pre_diabetes": 1, "dm2": 2}).astype(float)
for gk in CORES_GRUPO:
    estat[f"grupo_{gk}"] = (estat.grupo == gk).astype(int)
estat = estat.drop(columns=["sexo", "grupo", "triglicerideos", "hdl"])
estat[["homa_ir", "tg_hdl"]].join(bio.set_index("participant_id").grupo).groupby("grupo").median().rename(index=NOMES_GRUPO).round(2)
""")
md(T["s64_resp"])

md(T["s65"])
code(r"""
riqueza = mic.set_index("participant_id").sum(axis=1).rename("riqueza")
riqueza = riqueza.replace(0, np.nan)  # participante 48: todas as 1979 colunas zeradas = exame ausente
g2 = gut.set_index("participant_id")
print("Spearman entre o escore 'Active Microbial Diversity' e a riqueza medida no microbes.csv:",
      round(spearmanr(g2.loc[riqueza.index, "Active Microbial Diversity"], riqueza, nan_policy="omit").correlation, 2))
print("Spearman entre o escore 'Metabolic Fitness' e a HbA1c:",
      round(spearmanr(g2.loc[estat.index, "Metabolic Fitness"], estat.hba1c, nan_policy="omit").correlation, 2))
""")
md(T["s65_dir"])

code(r"""
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OrdinalEncoder
M = mic.set_index("participant_id").reindex(ids).fillna(0)
M_treino = M.loc[[p for p in treino_ids if p in M.index and riqueza.get(p) == riqueza.get(p)]]
svd = TruncatedSVD(n_components=3, random_state=SEED).fit(M_treino)
print("Variância explicada pelos 3 componentes (ajustados só no treino):", svd.explained_variance_ratio_.round(3))
micro = pd.DataFrame(svd.transform(M), index=M.index, columns=["mic_svd1", "mic_svd2", "mic_svd3"]).join(riqueza)
micro.loc[micro.riqueza.isna(), ["mic_svd1", "mic_svd2", "mic_svd3"]] = np.nan

# Escores Viome: já são ordinais (1 < 2 < 3). Resumimos em um índice médio e em 2 componentes
gut_cols = [c for c in g2.columns]
g_ord = g2.reindex(ids)[gut_cols]
g_ord = g_ord.fillna(g_ord.loc[[p for p in treino_ids if p in g_ord.index]].median())
gut_feat = pd.DataFrame({"gut_indice_medio": g_ord.mean(axis=1)})
svd_g = TruncatedSVD(n_components=2, random_state=SEED).fit(g_ord.loc[treino_ids] - g_ord.loc[treino_ids].mean())
gut_feat[["gut_svd1", "gut_svd2"]] = svd_g.transform(g_ord - g_ord.loc[treino_ids].mean())
intestino = micro.join(gut_feat)
intestino.describe().T.round(2)
""")
md(T["s65_resp"])

md(T["s66"])
code(r"""
# Comportamento observado em cada dia, com a mesma função que o recomendador vai usar nos planos
pp_dia = pp.copy()
comp = []
for (p, d), dd in diario.groupby(["participant_id", "day_index"]):
    r = pp_dia[(pp_dia.participant_id == p) & (pp_dia.day_index == d)]
    ontem = pp_dia[(pp_dia.participant_id == p) & (pp_dia.day_index == d - 1)]
    ult = ontem.hora.max() if len(ontem) else None
    row = utils.comportamento_dia(r, dd.mets_medio.iloc[0], dd.min_ativos.iloc[0], dd.min_sedentarios.iloc[0], ult)
    row.update({"participant_id": p, "day_index": d})
    comp.append(row)
comp = pd.DataFrame(comp)
BEH = [c for c in comp.columns if c not in ("participant_id", "day_index", "dieta_suspeita")]
print(f"{len(comp)} participante-dias; {comp.dieta_suspeita.mean():.0%} marcados como possível subnotificação")
comp[BEH].describe().T.round(1)
""")

code(r"""
# Média do comportamento no histórico (D1-6), ignorando dias de dieta suspeita
hist_comp = (comp[comp.day_index.between(1, 6) & (comp.dieta_suspeita == 0)]
             .groupby("participant_id")[BEH].mean().add_prefix("hc_"))

def monta_amostras(comp, diario, alvos=(7, 8, 9)):
    linhas = []
    cd = comp.set_index(["participant_id", "day_index"])
    dg = diario.set_index(["participant_id", "day_index"])
    for p in ids:
        if p not in hist.index or p not in hist_comp.index:
            continue
        for d in alvos:
            if (p, d) not in cd.index or (p, d) not in dg.index:
                continue
            row = {"participant_id": p, "dia_alvo": d}
            for c in BEH:
                row[f"d_{c}"] = cd.loc[(p, d), c] - hist_comp.loc[p, f"hc_{c}"]
            for c in ["carbo", "carbo_jantar", "hora_jantar", "mets_medio", "mets_pos_refeicao"]:
                row[f"ontem_{c}"] = (cd.loc[(p, d - 1), c] - hist_comp.loc[p, f"hc_{c}"]) if (p, d - 1) in cd.index else np.nan
            row["dieta_suspeita"] = cd.loc[(p, d), "dieta_suspeita"]
            row["y_delta"] = dg.loc[(p, d), "media"] - hist.loc[p, "h_media"]
            row["y_tir"] = dg.loc[(p, d), "tir_70_140"]
            row["y_valido"] = dg.loc[(p, d), "valido"]
            linhas.append(row)
    return pd.DataFrame(linhas)

amostras = monta_amostras(comp, diario)
dia_df = (amostras.merge(hist, left_on="participant_id", right_index=True)
          .merge(hist_comp, left_on="participant_id", right_index=True)
          .merge(sig.add_prefix("sig_"), left_on="participant_id", right_index=True)
          .merge(estat, left_on="participant_id", right_index=True)
          .merge(intestino, left_on="participant_id", right_index=True))
dia_df = dia_df[dia_df.participant_id.isin(incluidos) & dia_df.y_valido.astype(bool)].reset_index(drop=True)
dia_df["conjunto"] = np.where(dia_df.participant_id.isin(teste_ids), "teste", "treino")
print(dia_df.shape)
print(dia_df.groupby(["conjunto", "dia_alvo"]).size().unstack())
""")
md(T["s66_resp"])

md(T["s67"])
code(r"""
tr = dia_df[dia_df.conjunto == "treino"]
num = tr.select_dtypes("number").drop(columns=["participant_id", "y_valido"], errors="ignore")
corr_alvo = num.corr()["y_delta"].drop(["y_delta", "y_tir"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 11))
top = pd.concat([corr_alvo.head(12), corr_alvo.tail(12)])
ax.barh(top.index, top.values, color=np.where(top.values > 0, "#e76f51", "#2a9d8f"))
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="Correlação de Pearson com y_delta (D_alvo − média D1–6)", title="Os 24 atributos mais correlacionados com o alvo (treino)")
plt.tight_layout(); plt.show()
print("Correlação com o alvo da glicose média ABSOLUTA do histórico:", round(num.corr().loc["h_media", "y_delta"], 3))
""")
md(T["s67_resp"])

code(r"""
# Salva tudo que a modelagem vai usar
dia_df.to_parquet("data/processed/dataset_dia.parquet", index=False)
pp_sig.drop(columns=["timestamp"]).assign(timestamp=pp_sig.timestamp).to_parquet("data/processed/dataset_refeicao.parquet", index=False)
""")
