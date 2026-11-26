# ===================== SEÇÕES 7 e 8 — BASELINES E MODELOS =====================
T = {}
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "part4_textos.py")).read())

md(T["s7"])
code(r"""
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from utils import display_scores

dia_tr = dia_df[dia_df.conjunto == "treino"].reset_index(drop=True)
dia_te = dia_df[dia_df.conjunto == "teste"].reset_index(drop=True)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds_dia = list(cv.split(dia_tr, dia_tr.participant_id.map(grupo_de), dia_tr.participant_id))

def avalia_cv(make_model, X, y, folds, peso_eval):
    # Treina em 4 folds de PARTICIPANTES e mede MAE/RMSE no fold restante, só nas linhas marcadas em peso_eval (D9)
    maes, rmses, oof = [], [], np.full(len(y), np.nan)
    for tr_i, va_i in folds:
        m = make_model().fit(X.iloc[tr_i], y.iloc[tr_i])
        p = m.predict(X.iloc[va_i]); oof[va_i] = p
        ev = peso_eval[va_i]
        maes.append(mean_absolute_error(y.iloc[va_i][ev], p[ev]))
        rmses.append(np.sqrt(mean_squared_error(y.iloc[va_i][ev], p[ev])))
    return np.array(maes), np.array(rmses), oof

e9 = (dia_tr.dia_alvo == 9).to_numpy()
y_tr = dia_tr.y_delta
resultados = {}
def registra(nome, maes, rmses):
    resultados[nome] = {"MAE": maes.mean(), "MAE_dp": maes.std(), "RMSE": rmses.mean()}
    print(f"== {nome}"); display_scores(maes)

class Constante:
    # Baseline como "modelo": prevê uma coluna pronta (não aprende nada)
    def __init__(self, col=None): self.col = col
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X)) if self.col is None else X[self.col].to_numpy()

dia_tr["base_d6"] = dia_tr.h_ultimo_dia - dia_tr.h_media
dia_te["base_d6"] = dia_te.h_ultimo_dia - dia_te.h_media
registra("Baseline 1: D9 = média D1–6", *avalia_cv(lambda: Constante(), dia_tr, y_tr, folds_dia, e9)[:2])
registra("Baseline 2: D9 = média do D6", *avalia_cv(lambda: Constante("base_d6"), dia_tr, y_tr, folds_dia, e9)[:2])
POUCOS = ["h_media", "hba1c", "d_carbo", "d_mets_medio"]
registra("Baseline 3: regressão linear (4 atributos)",
         *avalia_cv(lambda: make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
                    dia_tr[POUCOS], y_tr, folds_dia, e9)[:2])
""")
md(T["s7_resp"])

# ----------------------------- modelo de refeição -----------------------------
md(T["s81"])
code(r"""
ref_df = (pp_sig[pp_sig.valida & ~pp_sig.macro_inconsistente]
          .merge(estat, left_on="participant_id", right_index=True).reset_index(drop=True))
for t_ in ordem:
    ref_df[f"tipo_{t_}"] = (ref_df.tipo == t_).astype(int)
ref_df["padronizada"] = ref_df.padronizada.astype(int)
ref_df["isolada"] = ref_df.isolada.astype(int)
MEAL_B = ["carbo", "fibra", "proteina", "gordura", "calorias", "carbo_liq", "razao_carbo_fibra", "razao_protgord_carbo",
          "frac_kcal_carbo", "hora", "manha", "noite", "tipo_cafe", "tipo_almoco", "tipo_jantar", "tipo_lanche",
          "padronizada", "glicose_pre", "tendencia_pre_30min", "mets_pos_60", "carbo_outras_2h", "isolada"]
MEAL_A = ["sig_" + c for c in SIG_COLS] + ["hba1c", "homa_ir", "imc", "idade", "grupo_ord"]
MEAL_X = MEAL_A + MEAL_B
ref_tr = ref_df[ref_df.participant_id.isin(treino_ids)].reset_index(drop=True)
ref_te = ref_df[ref_df.participant_id.isin(teste_ids)].reset_index(drop=True)
folds_ref = list(cv.split(ref_tr, ref_tr.participant_id.map(grupo_de), ref_tr.participant_id))
print(f"Refeições — treino: {len(ref_tr)} ({ref_tr.participant_id.nunique()} pessoas) | teste: {len(ref_te)} ({ref_te.participant_id.nunique()} pessoas)")
""")

code(r"""
todas = np.ones(len(ref_tr), dtype=bool)
res_ref = {}
def registra_ref(nome, maes, rmses):
    res_ref[nome] = {"MAE": maes.mean(), "MAE_dp": maes.std(), "RMSE": rmses.mean()}
    print(f"== {nome}"); display_scores(maes)

y_ref = ref_tr.iauc_2h
imp = lambda: SimpleImputer(strategy="median")
modelos_ref = {
    "Baseline: média do iAUC no treino": lambda: Constante(),
    "Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=10)),
    "Árvore de decisão": lambda: make_pipeline(imp(), DecisionTreeRegressor(random_state=SEED)),
    "Random Forest": lambda: make_pipeline(imp(), RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=SEED),
}
class MediaTreino:
    def fit(self, X, y): self.m = y.mean(); return self
    def predict(self, X): return np.full(len(X), self.m)
modelos_ref["Baseline: média do iAUC no treino"] = lambda: MediaTreino()
oof_ref = {}
for nome, mk in modelos_ref.items():
    maes, rmses, oof_ref[nome] = avalia_cv(mk, ref_tr[MEAL_X], y_ref, folds_ref, todas)
    registra_ref(nome, maes, rmses)
""")

code(r"""
# Overfitting da árvore (como na aula): erro no próprio treino vs. validação cruzada
arv = make_pipeline(imp(), DecisionTreeRegressor(random_state=SEED)).fit(ref_tr[MEAL_X], y_ref)
print("Árvore — MAE no próprio treino:", round(mean_absolute_error(y_ref, arv.predict(ref_tr[MEAL_X])), 1),
      "| MAE na validação cruzada:", round(res_ref["Árvore de decisão"]["MAE"], 1))
# Quanto vale a personalização? Mesmo modelo, sem os atributos da pessoa
for nome, cols in [("HGB só com a refeição (sem pessoa)", MEAL_B),
                   ("HGB refeição + clínicos (sem assinatura)", MEAL_B + ["hba1c", "homa_ir", "imc", "idade", "grupo_ord"])]:
    registra_ref(nome, *avalia_cv(modelos_ref["HistGradientBoosting"], ref_tr[cols], y_ref, folds_ref, todas)[:2])
""")
md(T["s81_resp"])

code(r"""
import keras
from keras import layers
keras.utils.set_random_seed(SEED)
os.makedirs("modelos", exist_ok=True)

def build_mlp(nA, nB, n_hidden=2, n_neurons=64, learning_rate=1e-3, dropout=0.1, peso_aux=0.2):
    # Topologia não sequencial (aula de RNA): input_A vai direto ao concatenate ("wide"),
    # input_B passa por camadas densas ("deep"); saída principal + saída auxiliar
    input_A = keras.Input(shape=[nA], name="input_A_pessoa")
    input_B = keras.Input(shape=[nB], name="input_B_comportamento")
    h = input_B
    for i in range(n_hidden):
        h = layers.Dense(n_neurons, activation="relu", name=f"oculta_{i + 1}")(h)
        if dropout:
            h = layers.Dropout(dropout, name=f"dropout_{i + 1}")(h)
    concat = layers.concatenate([input_A, h], name="concat")
    output = layers.Dense(1, name="principal")(concat)
    aux_output = layers.Dense(1, name="auxiliar")(h)
    model = keras.Model(inputs=[input_A, input_B], outputs=[output, aux_output])
    model.compile(loss=["mse", "mse"], loss_weights=[1 - peso_aux, peso_aux],
                  optimizer=keras.optimizers.Adam(learning_rate=learning_rate))
    return model

class MLPFuncional:
    # Envelopa a rede para ter fit/predict como os modelos do sklearn (imputação e escala ajustadas só no treino)
    def __init__(self, colsA, colsB, col_aux, aux_df=None, epochs=200, batch_size=32, verbose=0, checkpoint=None, **hp):
        self.colsA, self.colsB, self.col_aux, self.aux_df = colsA, colsB, col_aux, aux_df
        self.epochs, self.batch_size, self.verbose, self.checkpoint, self.hp = epochs, batch_size, verbose, checkpoint, hp
    def _prep(self, X, fit=False):
        if fit:
            self.pA = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X[self.colsA])
            self.pB = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X[self.colsB])
        return [self.pA.transform(X[self.colsA]), self.pB.transform(X[self.colsB])]
    def fit(self, X, y, X_val=None, y_val=None):
        keras.utils.set_random_seed(SEED)
        aux = X[self.col_aux].to_numpy(float)
        self.my, self.sy = y.mean(), y.std(); self.ma, self.sa = np.nanmean(aux), np.nanstd(aux)
        Y = [((y - self.my) / self.sy).to_numpy(), np.nan_to_num((aux - self.ma) / self.sa)]
        XA = self._prep(X, fit=True)
        if X_val is None:  # validação interna: 15% dos PARTICIPANTES do treino
            gs = X["participant_id"].unique(); rng = np.random.RandomState(SEED)
            val_p = rng.choice(gs, max(1, int(0.15 * len(gs))), replace=False)
            iv = X["participant_id"].isin(val_p).to_numpy()
        else:
            iv = None
        self.model = build_mlp(len(self.colsA), len(self.colsB), **self.hp)
        cbs = [keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)]
        if self.checkpoint:
            cbs.append(keras.callbacks.ModelCheckpoint(self.checkpoint, save_best_only=True))
        self.history = self.model.fit([a[~iv] for a in XA], [t[~iv] for t in Y], epochs=self.epochs,
                                      batch_size=self.batch_size, verbose=self.verbose, callbacks=cbs,
                                      validation_data=([a[iv] for a in XA], [t[iv] for t in Y]))
        return self
    def predict(self, X, aux=False):
        pm, pa = self.model.predict(self._prep(X), verbose=0)
        return pa.ravel() * self.sa + self.ma if aux else pm.ravel() * self.sy + self.my

ref_tr_ = ref_tr.assign(participant_id=ref_tr.participant_id)
mk_mlp_ref = lambda: MLPFuncional(MEAL_A, MEAL_B + ["participant_id"][:0], "pico_inc", n_hidden=2, n_neurons=64,
                                  learning_rate=1e-3, dropout=0.1)
X_ref_mlp = ref_tr[MEAL_X + ["participant_id", "pico_inc"]]
maes, rmses, oof_ref["MLP funcional"] = avalia_cv(mk_mlp_ref, X_ref_mlp, y_ref, folds_ref, todas)
registra_ref("MLP funcional (A: pessoa | B: refeição; aux: pico)", maes, rmses)
""")

code(r"""
# Curvas de aprendizagem da MLP de refeição (como na aula: pd.DataFrame(history.history).plot())
mlp_ref = MLPFuncional(MEAL_A, MEAL_B, "pico_inc", checkpoint="modelos/mlp_refeicao.keras",
                       n_hidden=2, n_neurons=64, learning_rate=1e-3, dropout=0.1).fit(X_ref_mlp, y_ref)
hh = pd.DataFrame(mlp_ref.history.history)
fig, ax = plt.subplots(figsize=(9, 4))
hh[["principal_loss", "val_principal_loss", "auxiliar_loss", "val_auxiliar_loss"]].plot(ax=ax)
ax.set(xlabel="Época", ylabel="MSE (alvos padronizados)", title="MLP de refeição: curvas de aprendizagem", ylim=(0, 1.5))
plt.show()
print("Época com menor perda de validação:", int(hh.val_loss.idxmin()) + 1, "de", len(hh))
""")
md(T["s81_mlp_resp"])

code(r"""
tab_ref = pd.DataFrame(res_ref).T.sort_values("MAE")
tab_ref.round(0)
""")

code(r"""
# Modelo de refeição escolhido: avaliação final nos participantes de TESTE
MELHOR_REF = "HistGradientBoosting"
modelo_ref = modelos_ref[MELHOR_REF]().fit(ref_tr[MEAL_X], y_ref)
p_te = modelo_ref.predict(ref_te[MEAL_X])
print(f"TESTE — {MELHOR_REF}: MAE = {mean_absolute_error(ref_te.iauc_2h, p_te):.0f} | "
      f"baseline (média do treino) = {mean_absolute_error(ref_te.iauc_2h, np.full(len(ref_te), y_ref.mean())):.0f}")
print(f"Spearman previsão × real no teste: {spearmanr(p_te, ref_te.iauc_2h).correlation:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].scatter(ref_te.iauc_2h, p_te, c=[CORES_GRUPO[grupo_de[p]] for p in ref_te.participant_id], s=14, alpha=0.6)
lim = [0, max(ref_te.iauc_2h.max(), p_te.max())]; axes[0].plot(lim, lim, "k--", lw=1)
axes[0].set(xlabel="iAUC real", ylabel="iAUC previsto", title="Modelo de refeição: participantes de teste")
# Previsão vs. real em algumas refeições do teste, ordenadas por carboidrato
ex = ref_te.assign(prev=p_te).sample(14, random_state=SEED).sort_values("prev")
xx = np.arange(len(ex))
axes[1].bar(xx - 0.2, ex.iauc_2h, width=0.4, label="real", color="#adb5bd")
axes[1].bar(xx + 0.2, ex.prev, width=0.4, label="previsto", color="#457b9d")
axes[1].set_xticks(xx); axes[1].set_xticklabels([f"P{p}\n{nomes[t][:3]} {c:.0f}g" for p, t, c in zip(ex.participant_id, ex.tipo, ex.carbo)], fontsize=7)
axes[1].set(ylabel="iAUC 0–2 h", title="14 refeições de teste sorteadas"); axes[1].legend()
plt.tight_layout(); plt.show()
""")
md(T["s81_teste_resp"])

# ----------------------------- ponte -----------------------------
md(T["s82"])
code(r"""
# Previsões do modelo de refeição para TODAS as refeições (inclusive sem glicose válida), fora da amostra:
# participantes de treino recebem previsão out-of-fold (o modelo nunca viu a pessoa); de teste, o modelo final
todas_ref = pp_sig.merge(estat, left_on="participant_id", right_index=True).reset_index(drop=True)
for t_ in ordem:
    todas_ref[f"tipo_{t_}"] = (todas_ref.tipo == t_).astype(int)
todas_ref["padronizada"] = todas_ref.padronizada.astype(int); todas_ref["isolada"] = todas_ref.isolada.astype(int)
# SEM VAZAMENTO: a glicose pré-refeição observada é glicose do próprio dia-alvo. Para a ponte (e para os planos)
# usamos o valor TÍPICO da pessoa para aquele tipo de refeição no D1-6, e tendência zero.
_h = pp[pp.day_index.between(1, 6)]
glic_pre_tipica = _h.groupby(["participant_id", "tipo"]).glicose_pre.median()
glic_pre_pessoa = _h.groupby("participant_id").glicose_pre.median()
todas_ref["glicose_pre"] = [glic_pre_tipica.get((p, t_), glic_pre_pessoa.get(p, np.nan)) for p, t_ in zip(todas_ref.participant_id, todas_ref.tipo)]
todas_ref["tendencia_pre_30min"] = 0.0
todas_ref["iauc_prev"] = np.nan
modelo_ref_de = {}
grupos_treino = np.array(treino_ids)
for k, (_, va_p) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        grupos_treino, [grupo_de[p] for p in grupos_treino], grupos_treino)):
    val_ids = set(grupos_treino[va_p])
    m = modelos_ref[MELHOR_REF]().fit(ref_tr.loc[~ref_tr.participant_id.isin(val_ids), MEAL_X],
                                      y_ref[~ref_tr.participant_id.isin(val_ids)])
    msk = todas_ref.participant_id.isin(val_ids)
    todas_ref.loc[msk, "iauc_prev"] = m.predict(todas_ref.loc[msk, MEAL_X])
    modelo_ref_de.update({p: m for p in val_ids})  # modelo que NÃO viu a pessoa (usado pelo recomendador)
modelo_ref_de.update({p: modelo_ref for p in teste_ids})
msk = todas_ref.participant_id.isin(teste_ids)
todas_ref.loc[msk, "iauc_prev"] = modelo_ref.predict(todas_ref.loc[msk, MEAL_X])

prev_dia = todas_ref.groupby(["participant_id", "day_index"]).iauc_prev.sum().rename("pred_iauc_dia").reset_index()
prev_hist = prev_dia[prev_dia.day_index.between(1, 6)].groupby("participant_id").pred_iauc_dia.mean().rename("hc_pred_iauc_dia")
def add_ponte(df):
    df = df.drop(columns=[c for c in ["d_pred_iauc", "ontem_pred_iauc", "hc_pred_iauc_dia"] if c in df], errors="ignore")
    df = df.merge(prev_hist, left_on="participant_id", right_index=True, how="left")
    pdia = prev_dia.set_index(["participant_id", "day_index"]).pred_iauc_dia
    df["d_pred_iauc"] = [pdia.get((p, d), np.nan) for p, d in zip(df.participant_id, df.dia_alvo)] - df.hc_pred_iauc_dia
    df["ontem_pred_iauc"] = [pdia.get((p, d - 1), np.nan) for p, d in zip(df.participant_id, df.dia_alvo)] - df.hc_pred_iauc_dia
    return df
dia_tr = add_ponte(dia_tr); dia_te = add_ponte(dia_te)
print("Correlação do atributo-ponte com o alvo (treino):", round(dia_tr[["d_pred_iauc", "y_delta"]].corr().iloc[0, 1], 3))
print("... só no D9:", round(dia_tr.loc[e9, ["d_pred_iauc", "y_delta"]].corr().iloc[0, 1], 3))
""")
md(T["s82_resp"])

# ----------------------------- modelo do dia -----------------------------
md(T["s83"])
code(r"""
CTX = [c for c in dia_tr.columns if c.startswith(("h_", "hc_", "sig_"))] + \
      ["idade", "imc", "hba1c", "glicose_jejum_lab", "insulina_jejum", "homa_ir", "tg_hdl", "sexo_M", "grupo_ord",
       "grupo_saudavel", "grupo_pre_diabetes", "grupo_dm2"]
CTX = [c for c in CTX if c != "h_n_dias"]
BEHAV = [c for c in dia_tr.columns if c.startswith(("d_", "ontem_"))] + ["dieta_suspeita"]
MICRO = list(intestino.columns)
X_ALL = CTX + BEHAV + MICRO
X_SEM_MICRO = CTX + BEHAV
print(f"{len(CTX)} atributos de contexto, {len(BEHAV)} de comportamento (incluindo a ponte), {len(MICRO)} de intestino")

modelos_dia = {
    "Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=30)),
    "Árvore de decisão": lambda: make_pipeline(imp(), DecisionTreeRegressor(random_state=SEED)),
    "Random Forest": lambda: make_pipeline(imp(), RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.3, n_jobs=-1, random_state=SEED)),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=8, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, subsample=0.8, colsample_bytree=0.5, min_child_weight=3, random_state=SEED),
}
oof_dia = {}
for nome, mk in modelos_dia.items():
    maes, rmses, oof_dia[nome] = avalia_cv(mk, dia_tr[X_SEM_MICRO], y_tr, folds_dia, e9)
    registra(nome, maes, rmses)
""")

code(r"""
# Três perguntas de projeto, respondidas com o mesmo protocolo de validação
def cv_so_d9(make_model, cols):
    # treina SÓ com linhas do D9 (sem aumento de dados)
    maes = []
    for tr_i, va_i in folds_dia:
        t9 = tr_i[e9[tr_i]]; v9 = va_i[e9[va_i]]
        m = make_model().fit(dia_tr.loc[t9, cols], y_tr[t9])
        maes.append(mean_absolute_error(y_tr[v9], m.predict(dia_tr.loc[v9, cols])))
    return np.array(maes)
comparacoes = {}
for nome in ["Ridge", "Random Forest", "HistGradientBoosting"]:
    mk = modelos_dia[nome]
    comparacoes[nome] = {
        "com aumento D7–9 (padrão)": resultados[nome]["MAE"],
        "sem aumento (só D9)": cv_so_d9(mk, X_SEM_MICRO).mean(),
        "+ microbioma/Viome": avalia_cv(mk, dia_tr[X_ALL], y_tr, folds_dia, e9)[0].mean(),
        "sem a ponte (modelo de refeição)": avalia_cv(mk, dia_tr[[c for c in X_SEM_MICRO if "pred_iauc" not in c]], y_tr, folds_dia, e9)[0].mean(),
        "só contexto (sem comportamento)": avalia_cv(mk, dia_tr[CTX], y_tr, folds_dia, e9)[0].mean(),
    }
pd.DataFrame(comparacoes).round(2)
""")
md(T["s83_resp"])

code(r"""
# MLP funcional no nível dia: input_A = pessoa (estáticos + assinatura), input_B = histórico + comportamento + ponte
A_DIA = [c for c in CTX if c.startswith("sig_")] + ["idade", "imc", "hba1c", "homa_ir", "tg_hdl", "sexo_M", "grupo_ord"]
B_DIA = [c for c in CTX if c.startswith(("h_", "hc_"))] + BEHAV
X_dia_mlp = dia_tr[A_DIA + B_DIA + ["participant_id", "y_tir"]]

# Busca aleatória de hiperparâmetros (o KerasRegressor da aula foi removido do Keras; fazemos o laço à mão,
# com as mesmas distribuições: reciprocal para a taxa de aprendizado)
from scipy.stats import reciprocal
rng = np.random.RandomState(SEED)
busca = []
for it in range(8):
    hp = {"n_hidden": int(rng.choice([1, 2, 3])), "n_neurons": int(rng.choice([8, 16, 32, 64])),
          "learning_rate": float(reciprocal(3e-4, 3e-2).rvs(random_state=rng)),
          "dropout": float(rng.choice([0.0, 0.2, 0.4])), "peso_aux": float(rng.choice([0.1, 0.3, 0.5]))}
    maes, _, _ = avalia_cv(lambda: MLPFuncional(A_DIA, B_DIA, "y_tir", batch_size=16, **hp), X_dia_mlp, y_tr, folds_dia, e9)
    busca.append({**hp, "MAE_cv": maes.mean(), "MAE_dp": maes.std()})
busca = pd.DataFrame(busca).sort_values("MAE_cv")
busca.round(4).head(6)
""")

code(r"""
HP_DIA = busca.iloc[0][["n_hidden", "n_neurons", "learning_rate", "dropout", "peso_aux"]].to_dict()
HP_DIA["n_hidden"] = int(HP_DIA["n_hidden"]); HP_DIA["n_neurons"] = int(HP_DIA["n_neurons"])
mk_mlp_dia = lambda: MLPFuncional(A_DIA, B_DIA, "y_tir", batch_size=16, **HP_DIA)
maes, rmses, oof_dia["MLP funcional"] = avalia_cv(mk_mlp_dia, X_dia_mlp, y_tr, folds_dia, e9)
registra("MLP funcional (melhor da busca)", maes, rmses)

mlp_dia = MLPFuncional(A_DIA, B_DIA, "y_tir", batch_size=16, checkpoint="modelos/mlp_dia.keras", **HP_DIA).fit(X_dia_mlp, y_tr)
hh = pd.DataFrame(mlp_dia.history.history)
fig, ax = plt.subplots(figsize=(9, 4))
hh[["principal_loss", "val_principal_loss", "auxiliar_loss", "val_auxiliar_loss"]].plot(ax=ax)
ax.set(xlabel="Época", ylabel="MSE (alvos padronizados)", title="MLP do nível dia: curvas de aprendizagem")
plt.show()
mlp_dia.model.summary()
""")
md(T["s83_mlp_resp"])

code(r"""
tab_dia = pd.DataFrame(resultados).T.sort_values("MAE")
fig, ax = plt.subplots(figsize=(9, 4.5))
cores = ["#adb5bd" if n.startswith("Baseline") else "#457b9d" for n in tab_dia.index]
ax.barh(tab_dia.index, tab_dia.MAE, xerr=tab_dia.MAE_dp, color=cores)
ax.axvline(resultados["Baseline 1: D9 = média D1–6"]["MAE"], color="#e76f51", ls="--", label="baseline 1")
ax.invert_yaxis(); ax.set(xlabel="MAE no D9 (mg/dL) — validação cruzada por participante", title="Modelo do dia: comparação")
ax.legend(); plt.tight_layout(); plt.show()
tab_dia.round(2)
""")
md(T["s84_resp"])

code(r"""
# Importância por permutação, calculada FORA da amostra (em cada fold de validação) para o modelo escolhido
from sklearn.inspection import permutation_importance
MELHOR_DIA = "Random Forest"
imps = []
for tr_i, va_i in folds_dia:
    m = modelos_dia[MELHOR_DIA]().fit(dia_tr.loc[tr_i, X_SEM_MICRO], y_tr[tr_i])
    r = permutation_importance(m, dia_tr.loc[va_i, X_SEM_MICRO], y_tr[va_i], n_repeats=20, random_state=SEED,
                               scoring="neg_mean_absolute_error")
    imps.append(r.importances_mean)
imp_s = pd.Series(np.mean(imps, axis=0), index=X_SEM_MICRO).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6))
top = imp_s.head(18)[::-1]
ax.barh(top.index, top.values, color=["#e9c46a" if c in BEHAV else "#457b9d" for c in top.index])
ax.set(xlabel="Aumento do MAE ao embaralhar o atributo (mg/dL)", title=f"Importância por permutação — {MELHOR_DIA} (fora da amostra)")
ax.barh([], [], color="#e9c46a", label="comportamento"); ax.barh([], [], color="#457b9d", label="contexto"); ax.legend()
plt.tight_layout(); plt.show()
""")
md(T["s84_imp_resp"])

md(T["s86"])
code(r"""
# O modelo reage ao comportamento? Mexemos SÓ nos atributos de comportamento das linhas do D9 e vemos a previsão
sens = {}
for nome in ["Random Forest", "XGBoost"]:
    mm = modelos_dia[nome]().fit(dia_tr[X_SEM_MICRO], y_tr)
    X0 = dia_tr.loc[e9, X_SEM_MICRO]; base = mm.predict(X0)
    for rot, col, dv in [("−50 g de carboidrato no dia", "d_carbo", -50), ("+0,8 MET após as refeições", "d_mets_pos_refeicao", 0.8),
                         ("−3.000 de iAUC previsto no dia", "d_pred_iauc", -3000)]:
        X1 = X0.copy(); X1[col] += dv
        sens.setdefault(rot, {})[nome] = (mm.predict(X1) - base).mean()
pd.DataFrame(sens).T.round(2)
""")
md(T["s86_sens"])
code(r"""
import statsmodels.formula.api as smf
# Painel de TODOS os dias (D1-9) dos participantes de treino: o efeito do comportamento DENTRO da pessoa
v_ = pp[pp.valida & pp.day_index.between(1, 9)].assign(padr=lambda d: d.padronizada.fillna(False).astype(bool))
agg_ = v_.groupby(["participant_id", "day_index"]).apply(lambda g: pd.Series({
    "carbo_padr": g.loc[g.padr, "carbo"].sum(), "carbo_livre": g.loc[~g.padr, "carbo"].sum(),
    "iauc_padr": g.loc[g.padr, "iauc_2h"].sum() / 1440, "iauc_obs": g.iauc_2h.sum() / 1440})).reset_index()
painel = (comp.merge(diario[["participant_id", "day_index", "media", "valido"]], on=["participant_id", "day_index"])
          .merge(agg_, on=["participant_id", "day_index"]).merge(sig[["fator_resposta"]], left_on="participant_id", right_index=True))
painel = painel[painel.valido & (painel.dieta_suspeita == 0) & painel.participant_id.isin(treino_ids)].dropna(subset=["mets_medio"])
def efeitos(formula):
    m = smf.ols(formula + " + C(participant_id)", data=painel).fit(cov_type="cluster", cov_kwds={"groups": painel.participant_id})
    t = [i for i in m.params.index if not i.startswith("C(") and i != "Intercept"]
    return pd.DataFrame({"coef": m.params[t], "IC95_inf": m.conf_int().loc[t, 0], "IC95_sup": m.conf_int().loc[t, 1], "p": m.pvalues[t]})
print(f"{len(painel)} participante-dias de {painel.participant_id.nunique()} participantes de treino\n")
print("(a) carboidrato padronizado (macros exatos) vs. carboidrato livre (estimado por foto):")
display(efeitos("media ~ carbo_padr + carbo_livre + mets_medio").round(4))
print("(b) o efeito do carboidrato depende da assinatura pessoal?")
display(efeitos("media ~ carbo_padr + carbo_padr:fator_resposta + carbo_livre + mets_medio").round(4))
print("(c) quanto da área pós-prandial (iAUC/1440) aparece na média do dia?")
tab_k = efeitos("media ~ iauc_padr")
display(tab_k.round(3))
K_IAUC = 1.0
""")
md(T["s86_resp"])
code(r"""
# Modelo de contexto h (usado no recomendador): Random Forest só com contexto, já avaliado na tabela de comparações
mk_h = modelos_dia["Random Forest"]
maes_h, rmses_h, _ = avalia_cv(mk_h, dia_tr[CTX], y_tr, folds_dia, e9)
registra("Random Forest só contexto (h)", maes_h, rmses_h)
modelo_h = mk_h().fit(dia_tr[CTX], y_tr)
""")

code(r"""
# Avaliação FINAL no conjunto de teste (usado uma única vez)
final = {}
m_dia = modelos_dia[MELHOR_DIA]().fit(dia_tr[X_SEM_MICRO], y_tr)
for nome, pred in [("Baseline 1: D9 = média D1–6", np.zeros(len(dia_te))),
                   ("Baseline 2: D9 = média do D6", dia_te.base_d6.to_numpy()),
                   ("Baseline 3: regressão linear (4 atributos)",
                    make_pipeline(imp(), LinearRegression()).fit(dia_tr[POUCOS], y_tr).predict(dia_te[POUCOS])),
                   ("Random Forest (todos os atributos)", m_dia.predict(dia_te[X_SEM_MICRO])),
                   ("Random Forest só contexto (h, usado no recomendador)", modelo_h.predict(dia_te[CTX])),
                   ("XGBoost", modelos_dia["XGBoost"]().fit(dia_tr[X_SEM_MICRO], y_tr).predict(dia_te[X_SEM_MICRO])),
                   ("HistGradientBoosting", modelos_dia["HistGradientBoosting"]().fit(dia_tr[X_SEM_MICRO], y_tr).predict(dia_te[X_SEM_MICRO])),
                   ("MLP funcional", mk_mlp_dia().fit(X_dia_mlp, y_tr).predict(dia_te[A_DIA + B_DIA + ["participant_id", "y_tir"]]))]:
    t9 = (dia_te.dia_alvo == 9).to_numpy()
    final[nome] = {"MAE D9 (9 pessoas)": mean_absolute_error(dia_te.y_delta[t9], pred[t9]),
                   "MAE D7–9 (27 dias)": mean_absolute_error(dia_te.y_delta, pred)}
pd.DataFrame(final).T.round(2)
""")
md(T["s85_resp"])
