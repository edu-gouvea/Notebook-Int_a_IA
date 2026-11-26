# ===================== SEÇÃO 4 — ANÁLISE EXPLORATÓRIA =====================
T = {}  # textos markdown, preenchidos em part2_textos.py
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "part2_textos.py")).read())

md(T["intro"])

code(r"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
incluidos = inv.index[inv.incluido].tolist()
grupo_de = bio.set_index("participant_id")["grupo"].astype(str)
ref19 = refeicoes[refeicoes.day_index.between(1, 9)].copy()
ref19["assinatura"] = ref19[["calorias", "carbo", "proteina", "gordura"]].round(1).astype(str).agg("/".join, axis=1)
n_pessoas = ref19.groupby("assinatura").participant_id.nunique()
padrao = n_pessoas[n_pessoas >= 5].index
ref19["padronizada"] = ref19.assinatura.isin(padrao)
print("Fração de refeições idênticas em >= 5 pessoas, por tipo:")
print(ref19.groupby("tipo").padronizada.mean().round(2).to_string())
""")

code(r"""
# Cardápio do protocolo: qual refeição padronizada cada dia teve (moda entre os participantes)
cardapio = (ref19[ref19.padronizada].groupby(["day_index", "tipo"]).assinatura
            .agg(lambda s: s.mode()[0]).unstack()[["cafe", "almoco"]])
cardapio["pessoas_que_seguiram_cafe"] = [
    (ref19[(ref19.day_index == d) & (ref19.tipo == "cafe")].assinatura == cardapio.loc[d, "cafe"]).sum() for d in cardapio.index]
cardapio.columns = ["Café (kcal/carbo/prot/gord)", "Almoço (kcal/carbo/prot/gord)", "nº de pessoas com esse café"]
cardapio.index.name = "Dia"
cardapio
""")

md(T["cardapio"])

# ---------- 4.1 curva diária
md(T["s41"])
code(r"""
cg = cgm5[cgm5.day_index.between(1, 9) & cgm5.participant_id.isin(incluidos)].copy()
cg["grupo"] = cg.participant_id.map(grupo_de)
cg["hora"] = cg.minuto_do_dia / 60
perfil = cg.groupby(["grupo", "participant_id", "minuto_do_dia"]).glicose.mean().reset_index()
fig, ax = plt.subplots(figsize=(11, 4.5))
for gname, gdf in perfil.groupby("grupo"):
    m = gdf.groupby("minuto_do_dia").glicose.agg(["mean", "sem"])
    h = m.index / 60
    ax.plot(h, m["mean"], color=CORES_GRUPO[gname], lw=2, label=NOMES_GRUPO[gname])
    ax.fill_between(h, m["mean"] - 1.96 * m["sem"], m["mean"] + 1.96 * m["sem"], color=CORES_GRUPO[gname], alpha=0.2)
ax.axhspan(70, 140, color="grey", alpha=0.08, label="alvo 70–140")
ax.set_xticks(range(0, 25, 2)); ax.set_xlabel("Hora do dia"); ax.set_ylabel("Glicose média (mg/dL)")
ax.set_title("Perfil glicêmico médio ao longo do dia (D1–D9, faixa = IC 95% entre participantes)")
ax.legend(); plt.show()
""")
md(T["s41_resp"])

# ---------- 4.2 pós-prandial
md(T["s42"])
code(r"""
pp, curvas = utils.postprandial(cgm5, refeicoes[refeicoes.day_index >= 1])
pp["grupo"] = pp.participant_id.map(grupo_de)
pp = pp.merge(ref19[["participant_id", "timestamp", "padronizada", "assinatura"]], on=["participant_id", "timestamp"], how="left")
pp["padronizada"] = pp["padronizada"].fillna(False).astype(bool)
boa = (pp.valida & pp.isolada).to_numpy()
print(f"{len(pp)} refeições; {pp.valida.mean():.0%} com glicose suficiente; {pp.isolada.mean():.0%} isoladas "
      f"(nenhuma outra refeição de -60 a +120 min); {boa.sum()} válidas e isoladas")
pp[["iauc_2h", "pico_inc", "t_pico", "glicose_pre", "mets_pos_60"]].describe().round(1)
""")

code(r"""
def plot_curvas(ax, mascara_por_rotulo, cores, titulo):
    for rot, msk in mascara_por_rotulo.items():
        c = curvas[msk & boa]
        m, se = np.nanmean(c, axis=0), np.nanstd(c, axis=0) / np.sqrt(np.isfinite(c).sum(axis=0))
        ax.plot(utils.OFFSETS, m, lw=2, color=cores[rot], label=f"{rot} (n={len(c)})")
        ax.fill_between(utils.OFFSETS, m - 1.96 * se, m + 1.96 * se, color=cores[rot], alpha=0.2)
    ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Minutos desde a refeição"); ax.set_ylabel("Glicose − linha de base (mg/dL)")
    ax.set_title(titulo); ax.legend(fontsize=8)

g = pp.grupo.to_numpy(); t = pp.tipo.to_numpy()
faixa = pd.cut(pp.carbo, [-1, 20, 50, 80, 1000], labels=["≤20 g", "20–50 g", "50–80 g", ">80 g"]).astype(str).to_numpy()
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
plot_curvas(axes[0], {NOMES_GRUPO[k]: g == k for k in CORES_GRUPO},
            {NOMES_GRUPO[k]: v for k, v in CORES_GRUPO.items()}, "Por grupo clínico")
cores_tipo = {"Café": "#e9c46a", "Almoço": "#2a9d8f", "Jantar": "#264653", "Lanche": "#f4a261"}
plot_curvas(axes[1], {nomes[k]: t == k for k in ordem}, cores_tipo, "Por tipo de refeição")
cores_faixa = dict(zip(["≤20 g", "20–50 g", "50–80 g", ">80 g"], ["#a8dadc", "#457b9d", "#1d3557", "#e63946"]))
plot_curvas(axes[2], {k: faixa == k for k in cores_faixa}, cores_faixa, "Por faixa de carboidrato")
fig.suptitle("Curva pós-prandial média (refeições isoladas; faixa = IC 95%)", y=1.02)
plt.tight_layout(); plt.show()
""")
md(T["s42_resp"])

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
for ax, gk in zip(axes, CORES_GRUPO):
    plot_curvas(ax, {nomes[k]: (t == k) & (g == gk) for k in ordem}, cores_tipo, NOMES_GRUPO[gk])
fig.suptitle("Curva pós-prandial por tipo de refeição dentro de cada grupo", y=1.02)
plt.tight_layout(); plt.show()
""")
md(T["s42b_resp"])

# ---------- 4.3 carbo x iAUC e macros
md(T["s43"])
code(r"""
v = pp[pp.valida & pp.isolada & ~pp.macro_inconsistente].copy()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for gk, cor in CORES_GRUPO.items():
    x = v[v.grupo == gk]
    axes[0].scatter(x.carbo, x.iauc_2h, s=10, alpha=0.35, color=cor, label=NOMES_GRUPO[gk])
    b = np.polyfit(x.carbo.clip(upper=150), x.iauc_2h, 1); xs = np.linspace(0, 150, 50)
    axes[0].plot(xs, np.polyval(b, xs), color=cor, lw=2.5)
    axes[1].scatter(x.carbo, x.pico_inc, s=10, alpha=0.35, color=cor)
    b = np.polyfit(x.carbo.clip(upper=150), x.pico_inc, 1); axes[1].plot(xs, np.polyval(b, xs), color=cor, lw=2.5)
axes[0].set(xlim=(0, 150), xlabel="Carboidrato da refeição (g)", ylabel="iAUC 0–2 h (mg/dL·min)", title="Carboidrato × iAUC de 2 h")
axes[1].set(xlim=(0, 150), xlabel="Carboidrato da refeição (g)", ylabel="Pico incremental (mg/dL)", title="Carboidrato × pico")
axes[0].legend(); plt.tight_layout(); plt.show()
print("Correlação de Spearman com o iAUC de 2 h:")
print(v[["carbo", "fibra", "proteina", "gordura", "calorias", "hora", "glicose_pre", "mets_pos_60"]]
      .corrwith(v.iauc_2h, method="spearman").round(2).to_string())
""")
md(T["s43_resp"])

code(r"""
# Experimento natural: três cafés com os MESMOS 66 g de carboidrato
cafes66 = {"448.0/66.0/22.0/10.5": "base (22 g prot, 10 g gord)",
           "608.0/66.0/66.0/10.5": "+ proteína (66 g prot)",
           "712.0/66.0/22.0/42.0": "+ gordura (42 g gord)"}
x = pp[pp.valida & pp.assinatura.isin(cafes66)].copy()
x["cafe"] = x.assinatura.map(cafes66)
# média por pessoa x café (o café base aparece 2x: D1 e D6)
xp = x.groupby(["participant_id", "cafe"]).iauc_2h.mean().unstack().dropna()
print(f"{len(xp)} participantes comeram os três cafés com glicose válida")
print(xp.median().round(0).to_string())
from scipy.stats import wilcoxon
for alt in ["+ proteína (66 g prot)", "+ gordura (42 g gord)"]:
    dif = xp[alt] - xp["base (22 g prot, 10 g gord)"]
    print(f"{alt}: mediana da diferença pareada {dif.median():.0f} ({(dif < 0).mean():.0%} das pessoas tiveram iAUC menor), "
          f"Wilcoxon p = {wilcoxon(dif).pvalue:.4f}")
fig, ax = plt.subplots(figsize=(8, 4.5))
ordem_cafe = list(cafes66.values())
for pid, row in xp.iterrows():
    ax.plot(ordem_cafe, row[ordem_cafe], color=CORES_GRUPO[grupo_de[pid]], alpha=0.35, lw=1)
ax.plot(ordem_cafe, xp[ordem_cafe].median(), color="k", lw=3, marker="o", label="mediana")
ax.set_ylabel("iAUC 0–2 h (mg/dL·min)"); ax.set_title("Mesmo carboidrato (66 g), composição diferente — cada linha é uma pessoa")
ax.legend(); plt.show()
""")
md(T["s43b_resp"])

code(r"""
import statsmodels.formula.api as smf
x = v.dropna(subset=["fibra", "mets_pos_60", "glicose_pre"]).copy()
x["periodo"] = pd.cut(x.hora, [0, 11, 16, 24], labels=["manha", "tarde", "noite"], right=False)
x["livre"] = (~x.padronizada).astype(int)
modelo = smf.ols("iauc_2h ~ carbo + fibra + proteina + gordura + C(periodo) + mets_pos_60 + glicose_pre"
                 " + C(participant_id)", data=x).fit()
tab = pd.DataFrame({"coef": modelo.params, "IC95_inf": modelo.conf_int()[0], "IC95_sup": modelo.conf_int()[1], "p": modelo.pvalues})
tab = tab.loc[[i for i in tab.index if not i.startswith("C(participant_id)") and i != "Intercept"]]
print(f"n = {len(x)} refeições, R² = {modelo.rsquared:.2f} (com efeito fixo de participante)")
tab.round(3)
""")
md(T["s43c_resp"])

# ---------- 4.4 horário
md(T["s44"])
code(r"""
x = v[v.carbo.between(40, 100)].copy()
x["periodo"] = pd.cut(x.hora, [0, 11, 16, 24], labels=["Manhã (<11h)", "Tarde (11–16h)", "Noite (≥16h)"], right=False)
x["iauc_por_g"] = x.iauc_2h / x.carbo
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.boxplot(data=x, x="periodo", y="iauc_por_g", hue="grupo", hue_order=list(CORES_GRUPO), palette=CORES_GRUPO,
            ax=axes[0], fliersize=1)
axes[0].set(xlabel="", ylabel="iAUC por grama de carboidrato", title="Refeições com 40–100 g de carboidrato")
h, l = axes[0].get_legend_handles_labels(); axes[0].legend(h, [NOMES_GRUPO[i] for i in l], fontsize=8)
# comparação dentro da pessoa, só refeições livres (jantar e lanche) vs almoço padronizado
y = x.groupby(["participant_id", "periodo"], observed=True).iauc_por_g.median().unstack()
axes[1].scatter(y["Manhã (<11h)"], y["Noite (≥16h)"], c=[CORES_GRUPO[grupo_de[p]] for p in y.index], s=35)
lim = [0, np.nanmax(y.values) * 1.05]; axes[1].plot(lim, lim, "k--", lw=1)
axes[1].set(xlabel="Manhã: iAUC/g (mediana da pessoa)", ylabel="Noite: iAUC/g (mediana da pessoa)",
            title="Cada ponto é uma pessoa (acima da diagonal = noite pior)")
plt.tight_layout(); plt.show()
ok = y[["Manhã (<11h)", "Noite (≥16h)"]].dropna()
print(f"Pessoas com resposta por grama maior de manhã do que à noite: {(ok.iloc[:, 0] > ok.iloc[:, 1]).sum()} de {len(ok)}")
""")
md(T["s44_resp"])

# ---------- 4.5 atividade pós-refeição
md(T["s45"])
code(r"""
x = v.dropna(subset=["mets_pos_60"]).copy()
# remove o efeito do carboidrato e da pessoa antes de olhar a atividade
res = smf.ols("pico_inc ~ carbo + fibra + proteina + gordura + C(participant_id)", data=x.dropna(subset=["fibra"])).fit()
x = x.loc[res.resid.index]; x["pico_residual"] = res.resid
x["mets_q"] = pd.qcut(x.mets_pos_60, 4, labels=["Q1 (mais parado)", "Q2", "Q3", "Q4 (mais ativo)"])
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.boxplot(data=x, x="mets_q", y="pico_residual", ax=axes[0], color="#8ab17d", fliersize=1)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set(xlabel="Quartil de METs médios nos 60 min após comer", ylabel="Pico residual (mg/dL)",
            title="Pico pós-prandial depois de descontar macros e pessoa")
print(x.groupby("mets_q", observed=True).agg(METs=("mets_pos_60", "median"), pico_residual=("pico_residual", "median"),
                                             n=("pico_residual", "size")).round(2).to_string())
mask_ativa = (x.mets_q == "Q4 (mais ativo)").to_numpy(); mask_parada = (x.mets_q == "Q1 (mais parado)").to_numpy()
idx = x.index.to_numpy()
pos = pp.index.get_indexer(idx)
for msk, rot, cor in [(mask_parada, "Q1: mais parado", "#adb5bd"), (mask_ativa, "Q4: mais ativo", "#2a9d8f")]:
    c = curvas[pos[msk]]
    axes[1].plot(utils.OFFSETS, np.nanmean(c, axis=0), lw=2.5, color=cor, label=f"{rot} (n={msk.sum()})")
axes[1].axvline(0, color="k", ls=":", lw=0.8); axes[1].axvspan(0, 60, color="#2a9d8f", alpha=0.07)
axes[1].set(xlabel="Minutos desde a refeição", ylabel="Glicose − linha de base (mg/dL)", title="Curva média: parado vs. ativo após comer")
axes[1].legend(); plt.tight_layout(); plt.show()
""")
md(T["s45_resp"])

# ---------- 4.6 variabilidade entre pessoas
md(T["s46"])
code(r"""
def inclinacao(g):
    if len(g) < 10 or g.carbo.std() < 5:
        return np.nan
    return np.polyfit(g.carbo, g.iauc_2h, 1)[0]
incl = v.groupby("participant_id").apply(inclinacao).dropna().rename("iauc_por_g").to_frame()
incl["grupo"] = incl.index.map(grupo_de)
incl = incl.sort_values("iauc_por_g")
fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [2, 1]})
axes[0].bar(range(len(incl)), incl.iauc_por_g, color=[CORES_GRUPO[gk] for gk in incl.grupo])
axes[0].set_xticks(range(len(incl))); axes[0].set_xticklabels(incl.index, fontsize=7, rotation=90)
axes[0].set(xlabel="Participante", ylabel="Inclinação: iAUC por g de carboidrato", title="Sensibilidade individual ao carboidrato")
for gk, cor in CORES_GRUPO.items():
    axes[0].bar(0, 0, color=cor, label=NOMES_GRUPO[gk])
axes[0].legend()
# mesma refeição, pessoas diferentes: almoço padronizado mais comum
alm = pp[pp.valida & pp.padronizada & (pp.tipo == "almoco")]
top = "555.0/94.0/12.0/13.0"  # almoço padronizado rico em carboidrato (94 g) e pobre em proteína/gordura
a = alm[alm.assinatura == top].assign(grupo_nome=lambda d: d.grupo.map(NOMES_GRUPO))
sns.stripplot(data=a, x="grupo_nome", y="iauc_2h", order=list(NOMES_GRUPO.values()),
              palette={NOMES_GRUPO[k]: c for k, c in CORES_GRUPO.items()}, hue="grupo_nome", legend=False, ax=axes[1], size=6)
axes[1].set(xlabel="", ylabel="iAUC 0–2 h", title=f"O MESMO almoço (94 g de carbo, 555 kcal)\nem {len(a)} pessoas")
plt.tight_layout(); plt.show()
print(incl.groupby("grupo").iauc_por_g.describe().round(1))
print(f"Razão entre a pessoa mais e a menos sensível: {incl.iauc_por_g.max() / incl.iauc_por_g[incl.iauc_por_g > 0].min():.0f}x")
""")
md(T["s46_resp"])

code(r"""
# Reprodutibilidade: o café do D1 é repetido no D6 (e D2->D7, D3->D8, D5->D9)
pares = []
for (da, db) in [(1, 6), (2, 7), (3, 8), (5, 9)]:
    ca = pp[pp.valida & (pp.tipo == "cafe") & pp.padronizada & (pp.day_index == da)].set_index("participant_id")
    cb = pp[pp.valida & (pp.tipo == "cafe") & pp.padronizada & (pp.day_index == db)].set_index("participant_id")
    comum = ca.index.intersection(cb.index)
    comum = [p for p in comum if ca.loc[p, "assinatura"] == cb.loc[p, "assinatura"]]
    pares.append(pd.DataFrame({"primeira": ca.loc[comum, "iauc_2h"], "repeticao": cb.loc[comum, "iauc_2h"],
                               "par": f"D{da}→D{db}", "grupo": [grupo_de[p] for p in comum]}))
pares = pd.concat(pares)
from scipy.stats import spearmanr
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for gk, cor in CORES_GRUPO.items():
    s = pares[pares.grupo == gk]; ax.scatter(s.primeira, s.repeticao, color=cor, s=25, label=NOMES_GRUPO[gk], alpha=0.8)
lim = [0, pares[["primeira", "repeticao"]].max().max() * 1.05]; ax.plot(lim, lim, "k--", lw=1)
rho = spearmanr(pares.primeira, pares.repeticao).correlation
ax.set(xlabel="iAUC na primeira vez", ylabel="iAUC na repetição (mesmo café, 5 dias depois)",
       title=f"A resposta individual se repete? (Spearman ρ = {rho:.2f}, n = {len(pares)})")
ax.legend(); plt.show()
print(pares.groupby("par").apply(lambda d: pd.Series({"n": len(d), "rho": spearmanr(d.primeira, d.repeticao).correlation})).round(2))
""")
md(T["s46b_resp"])

# ---------- 4.7 nível dia
md(T["s47"])
code(r"""
dia = (cg.groupby(["participant_id", "day_index"])
         .agg(glicose_media=("glicose", "mean"), n=("glicose", "count"), mets_medio=("mets", "mean"))
         .query("n >= 0.7 * 288"))
comida = ref19.groupby(["participant_id", "day_index"]).agg(carbo=("carbo", "sum"), calorias=("calorias", "sum"),
                                                         carbo_jantar=("carbo", lambda s: s[ref19.loc[s.index, "tipo"] == "jantar"].sum()))
dia = dia.join(comida).dropna()
for c in ["carbo", "calorias", "mets_medio", "carbo_jantar"]:
    dia[c + "_ontem"] = dia.groupby(level=0)[c].shift(1)
# correlação DENTRO da pessoa: subtrai a média de cada participante
dentro = dia.drop(columns="n").groupby(level=0).transform(lambda s: s - s.mean())
corr_dentro = dentro.corr()["glicose_media"].drop("glicose_media").round(3)
corr_entre = dia.drop(columns="n").groupby(level=0).mean().corr()["glicose_media"].drop("glicose_media").round(3)
pd.DataFrame({"correlação DENTRO da pessoa (dia a dia)": corr_dentro, "correlação ENTRE pessoas (médias)": corr_entre})
""")
md(T["s47_resp"])
code(r'''
# O cardápio do protocolo muda o carboidrato de café+almoço de um dia para outro, IGUAL para todos.
# Isso funciona como uma intervenção: o dia com mais carboidrato padronizado tem glicose mais alta?
desvio_dia = dentro["glicose_media"].groupby(level=1).median()
carbo_proto = (ref19[ref19.padronizada].groupby(["day_index", "participant_id"]).carbo.sum()
               .groupby(level=0).median())
tab = pd.DataFrame({"carbo café+almoço do protocolo (g)": carbo_proto, "desvio mediano da glicose do dia (mg/dL)": desvio_dia}).loc[1:9]
display(tab.round(1).T)
r = tab.corr().iloc[0, 1]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(tab.iloc[:, 0], tab.iloc[:, 1], s=60, color="#457b9d")
for d, row in tab.iterrows():
    ax.annotate(f"D{d}", (row.iloc[0], row.iloc[1]), xytext=(5, 4), textcoords="offset points")
b = np.polyfit(tab.iloc[:, 0], tab.iloc[:, 1], 1); xs = np.linspace(tab.iloc[:, 0].min(), tab.iloc[:, 0].max(), 10)
ax.plot(xs, np.polyval(b, xs), "--", color="#e76f51")
ax.set(xlabel="Carboidrato padronizado do dia (café + almoço, g)", ylabel="Glicose do dia − média da pessoa (mediana, mg/dL)",
       title=f"Cardápio do protocolo × glicose do dia (r = {r:.2f}; {b[0]:.2f} mg/dL por g)")
plt.show()
''')

# ---------- 4.8 previsibilidade D9
md(T["s48"])
code(r"""
gd = (cg.groupby(["participant_id", "day_index"]).glicose.agg(["mean", "count"])
        .query("count >= 0.7 * 288")["mean"].unstack())
gd = gd.loc[gd.index.isin(incluidos)]
d16 = gd.loc[:, 1:6].mean(axis=1)
alvo = gd[9]
ok = alvo.notna() & d16.notna()
mae = lambda a, b: (a - b).abs().mean()
base = pd.DataFrame({
    "MAE (mg/dL)": [mae(alvo[ok], d16[ok]), mae(alvo[ok], gd.loc[ok, 6]), mae(alvo[ok], alvo[ok].mean())],
}, index=["D9 = média D1–6 da pessoa", "D9 = média do D6", "D9 = média geral (ignora a pessoa)"])
print(f"n = {ok.sum()} participantes; desvio padrão do D9 entre pessoas = {alvo[ok].std():.1f} mg/dL")
print(f"Correlação média D1–6 × D9: r = {np.corrcoef(d16[ok], alvo[ok])[0, 1]:.3f}")
display(base.round(1))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].scatter(d16[ok], alvo[ok], c=[CORES_GRUPO[grupo_de[p]] for p in d16[ok].index], s=40)
lim = [d16.min() - 5, max(d16.max(), alvo.max()) + 5]; axes[0].plot(lim, lim, "k--", lw=1)
axes[0].set(xlabel="Glicose média D1–6 (mg/dL)", ylabel="Glicose média D9 (mg/dL)", title="O D9 se parece muito com o histórico")
desvio = gd.sub(d16, axis=0)
for p, row in desvio.iterrows():
    axes[1].plot(row.index, row.values, color=CORES_GRUPO[grupo_de[p]], alpha=0.3)
axes[1].plot(desvio.columns, desvio.median(), color="k", lw=3, label="mediana")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(xlabel="Dia", ylabel="Glicose do dia − média D1–6 (mg/dL)", title="Variação dia a dia em torno da média da pessoa")
axes[1].legend(); plt.tight_layout(); plt.show()
""")
md(T["s48_resp"])

md(T["sintese"])
