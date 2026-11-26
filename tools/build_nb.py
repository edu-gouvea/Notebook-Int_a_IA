"""Gera o notebook CGMacros_Recomendador.ipynb (seções 1-3)."""
import nbformat as nbf

NB_PATH = "/home/edu_gouvea/Documentos/pythonzinho/Notebook_IA/CGMacros_Recomendador.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================
md(r"""
# Sistema de recomendação para reduzir a glicose no D9 — CGMacros

**Disciplina:** Introdução à Inteligência Artificial — UFPB
**Integrantes:** _Nome 1_ e _Nome 2_

**Enunciado.** Implementar um sistema de recomendação em saúde que leia as informações de seis dias (D1..6) e indique um comportamento para os próximos 3 dias (D7..9) de modo a reduzir a glicose no último dia (D9).

**Resumo da abordagem.** O CGMacros é um conjunto de dados observacional: 45 adultos usaram dois sensores contínuos de glicose, uma pulseira Fitbit e fotografaram tudo o que comeram durante cerca de dez dias, sem que ninguém recebesse qualquer intervenção. Por isso o nosso recomendador não pode simplesmente "copiar o que deu certo para alguém"; ele precisa ser baseado em modelo. Primeiro aprendemos, com os dados, uma função que prevê a glicose do D9 a partir do histórico da pessoa (D1–6) e do comportamento que ela adota nos dias D7–9. Depois procuramos, dentro de um conjunto de comportamentos realistas e seguros para aquela pessoa, aquele que minimiza a previsão. Antes de qualquer modelo, porém, seguimos a filosofia *data-centric* vista em aula: boa parte do trabalho está em entender, limpar e documentar os dados, e é por isso que as três primeiras seções deste notebook são dedicadas a isso.
""")

code(r"""
import os, random, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # silencia mensagens internas do TensorFlow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import utils

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = utils.RANDOM_STATE  # 42 em todo o trabalho
random.seed(SEED); np.random.seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
CORES_GRUPO = {"saudavel": "#2a9d8f", "pre_diabetes": "#e9c46a", "dm2": "#e76f51"}
NOMES_GRUPO = {"saudavel": "Saudável", "pre_diabetes": "Pré-diabetes", "dm2": "DM2"}
os.makedirs("data/processed", exist_ok=True)
print("Dados brutos em:", utils.RAW_DIR)
""")

# =====================================================================
md(r"""
## 2. Entendendo o dataset (Passo 1 da aula)

No notebook *DataCentric* o primeiro passo foi "baixar e entender os dados" com `head()`, `info()`, `describe()` e histogramas, antes de qualquer decisão. Aqui fazemos o mesmo, com uma diferença importante: o CGMacros não é uma tabela única como o `housing.csv`, e sim uma pasta por participante com séries temporais minuto a minuto, mais três tabelas complementares. O arquivo `CGMacros_dateshifted365.zip` foi descompactado em `data/raw/`. Um primeiro achado é que o ZIP **não traz os dicionários de dados (`DataDictionary_*.csv`) nem o `parse_data.ipynb`** mencionados na página do PhysioNet; por isso todo o significado das colunas abaixo foi deduzido olhando os próprios dados, e cada dedução está justificada.
""")

code(r"""
pastas = sorted(p for p in os.listdir(utils.RAW_DIR) if os.path.isdir(os.path.join(utils.RAW_DIR, p)))
arquivos_soltos = sorted(p for p in os.listdir(utils.RAW_DIR) if not os.path.isdir(os.path.join(utils.RAW_DIR, p)))
ids = utils.list_participants()
faltando = sorted(set(range(1, 50)) - set(ids))
print(f"{len(pastas)} pastas de participante, arquivos complementares: {arquivos_soltos}")
print(f"{len(ids)} participantes com CSV; IDs ausentes na faixa 1-49: {faltando}")
""")

md(r"""
A numeração vai de 1 a 49, mas só existem 45 participantes: faltam os IDs 24, 25, 37 e 40. Isso confirma o que a documentação diz. Por outro lado, nesta versão do ZIP não encontramos a inconsistência `CGMMacros-0XX` nos nomes; todas as pastas seguem o padrão `CGMacros-0XX`. Mesmo assim, a função `load_participant` em `utils.py` procura o arquivo com uma expressão regular tolerante (`CGM+acros`), para que o código continue funcionando com outra versão do dataset.

A inconsistência real está **dentro** dos arquivos: os 45 CSVs não têm o mesmo conjunto de colunas. A célula abaixo agrupa os arquivos pelo cabeçalho.
""")

code(r"""
import glob
cabecalhos = {}
for pid in ids:
    cols = [c.strip() for c in pd.read_csv(utils._find_csv(pid), nrows=0).columns]
    cabecalhos.setdefault(tuple(cols), []).append(pid)
variantes = pd.DataFrame([{"n_arquivos": len(v), "participantes": v[:8] + (["..."] if len(v) > 8 else []),
                           "colunas": ", ".join(c for c in k if c != "Unnamed: 0")}
                          for k, v in cabecalhos.items()]).sort_values("n_arquivos", ascending=False)
variantes
""")

md(r"""
**O que podemos concluir desta tabela?** Há nove variantes de cabeçalho. Algumas são cosméticas: uma coluna de índice `Unnamed: 0` sobrando, a ordem `Dexcom GL`/`Libre GL` trocada, ou `Amount Consumed ` com um espaço no final. Outras mudam o conteúdo. Em 10 participantes, a coluna `METs` simplesmente não existe e no lugar dela aparece `Intensity`, uma escala grosseira de 0 a 3. Um participante (o 7) tem `Steps` e nenhuma coluna de calorias de atividade, e dois arquivos não têm `Amount Consumed`. Se tivéssemos escrito `df["METs"]` direto, o código quebraria em 11 dos 45 arquivos. Por isso o carregador normaliza os nomes e trata cada variante explicitamente.

Vamos olhar um arquivo cru, como na aula.
""")

code(r"""
cru = pd.read_csv(utils._find_csv(1))
cru.head(8)
""")

code(r"""
cru.info()
""")

code(r"""
cru.describe().T
""")

md(r"""
**O que essas três saídas mostram?** O arquivo tem uma linha por minuto (14.730 linhas, cerca de 10,2 dias). O Libre tem 100% das linhas preenchidas, o que é suspeito para um sensor que, segundo o fabricante, mede a cada 15 minutos. As colunas de refeição (`Meal Type`, `Calories`, `Carbs`...) só estão preenchidas em 43 linhas, uma por registro de refeição. E os `METs` vão de 10 a 129, o que não faz sentido fisiológico (um adulto em repouso gasta 1 MET, e correr rápido chega a uns 12). A hipótese é que o Fitbit exporta METs multiplicados por 10.

A documentação é contraditória sobre a taxa de amostragem ("1 minuto" vs. "Libre a cada 15 min e Dexcom a cada 5 min"). O gráfico abaixo resolve a dúvida: plotamos duas horas de dado minuto a minuto e marcamos os pontos onde a curva muda de inclinação.
""")

code(r"""
trecho = cru.iloc[600:720].copy()
trecho["t"] = pd.to_datetime(trecho["Timestamp"])
fig, ax = plt.subplots(figsize=(11, 4))
for col, cor in [("Libre GL", "#264653"), ("Dexcom GL", "#e76f51")]:
    v = trecho[col]
    quebra = v.diff().diff().abs().shift(-1) > 1e-6
    ax.plot(trecho["t"], v, color=cor, lw=1.2, label=f"{col} (linha de 1 min)")
    ax.scatter(trecho["t"][quebra], v[quebra], color=cor, s=28, zorder=3, label=f"{col}: mudança de inclinação")
ax.set_title("Participante 1: duas horas de dado minuto a minuto")
ax.set_xlabel("Horário"); ax.set_ylabel("Glicose (mg/dL)"); ax.legend(fontsize=8)
plt.show()
""")

md(r"""
**O que podemos concluir deste gráfico?** As duas curvas são feitas de segmentos de reta. O Libre muda de inclinação a cada 15 minutos e o Dexcom a cada 5 minutos. Ou seja, os autores do dataset **interpolaram linearmente** as leituras originais para uma grade de 1 minuto. As duas afirmações da documentação estão certas, só que falam de coisas diferentes: a grade do arquivo é de 1 minuto, mas a informação real chega a cada 15 min (Libre) ou 5 min (Dexcom).

Isso tem uma consequência séria. Se um sensor ficou duas horas sem ler, a interpolação desenha uma reta entre as pontas e a lacuna desaparece. Por isso o Libre aparece com "100% de cobertura". Usamos esse mesmo raciocínio para recuperar as lacunas. Numa reta, a segunda diferença é zero; os pontos onde ela não é zero são as leituras verdadeiras. Se a distância entre duas leituras verdadeiras passar de 45 min no Libre (mais de duas leituras perdidas) ou de 30 min no Dexcom (mais de cinco), apagamos os minutos internos e os tratamos como dado faltante. É a função `_real_reading_mask` do `utils.py`. Assim cumprimos a regra de interpolar apenas lacunas curtas sem inventar horas de dado. Nos 45 participantes, o Libre tinha 79 lacunas acima de uma hora que tinham sido "preenchidas" pela interpolação original, somando cerca de 500 horas.

Agora os histogramas, como na aula.
""")

code(r"""
cru.drop(columns=[c for c in cru.columns if c.startswith("Unnamed")]).hist(bins=50, figsize=(14, 9))
plt.suptitle("Histogramas do participante 1 (dado cru)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Quais observações podemos tirar desses histogramas?** A glicose do Libre fica concentrada abaixo da do Dexcom (picos em torno de 80 vs. 100 mg/dL), uma primeira pista de que os dois sensores não concordam no valor absoluto. Voltaremos a isso na seção 3.4. `METs` e `Calories (Activity)` têm exatamente o mesmo formato, o que sugere que uma é proporcional à outra. As colunas de refeição têm "rabo longo": a maioria das refeições tem menos de 50 g de carboidrato, mas algumas passam de 100 g.

### Tabelas complementares

O `bio.csv` tem uma linha por participante, com antropometria, exames de sangue e três glicemias de ponta de dedo medidas no dia da instalação dos sensores.
""")

code(r"""
bio_cru = pd.read_csv(os.path.join(utils.RAW_DIR, "bio.csv"))
bio_cru.info()
""")

code(r"""
bio = utils.load_bio()
bio[["idade", "imc", "peso_lb", "altura_pol", "hba1c", "glicose_jejum_lab", "insulina_jejum",
     "triglicerideos", "hdl", "ldl", "vldl", "col_hdl"]].describe().T.round(1)
""")

md(r"""
Três coisas chamam atenção. A primeira é que **não existe coluna de grupo clínico** (saudável / pré-diabetes / DM2), apesar de a documentação falar em 15/16/14 participantes. Reconstruímos o grupo com os cortes de HbA1c da American Diabetes Association (abaixo de 5,7% é normal, de 5,7% a 6,4% é pré-diabetes e a partir de 6,5% é diabetes), e o resultado bate exatamente com os números da documentação, como mostra a próxima célula. A segunda é que o peso está em libras (116–285) e a altura em polegadas (59–72). Convertemos para kg e cm. A terceira é que um participante tem LDL = 800, VLDL = 400 e colesterol/HDL = 400, valores fisiologicamente impossíveis. Esse participante tem triglicerídeos de 1150 mg/dL, e a fórmula de Friedewald usada para *calcular* o LDL não vale quando os triglicerídeos passam de 400. O laboratório provavelmente gravou códigos de "não calculável", e vamos tratar esses três valores como faltantes.
""")

code(r"""
print(bio["grupo"].value_counts().rename(index=NOMES_GRUPO))
bio.loc[bio["ldl"] > 300, ["participant_id", "triglicerideos", "colesterol", "hdl", "ldl", "vldl", "col_hdl"]]
""")

code(r"""
gut = utils.load_gut()
mic = utils.load_microbes()
print("gut_health_test:", gut.shape, "| valores distintos:", sorted(pd.unique(gut.iloc[:, 1:].values.ravel())))
print("IDs no gut que não têm dados de sensor:", sorted(set(gut.participant_id) - set(ids)))
print("microbes:", mic.shape, "| valores distintos:", sorted(pd.unique(mic.iloc[:, 1:].values.ravel())))
print("Riqueza (nº de bactérias presentes por pessoa):", mic.iloc[:, 1:].sum(axis=1).describe().round(0).to_dict())
""")

md(r"""
Os 22 escores Viome do `gut_health_test.csv` **já vêm codificados como 1, 2 e 3**, não como os textos "Good / Average / Not Optimal". Sem o dicionário de dados não sabemos se 1 significa "Good" ou "Not Optimal". Essa tabela também tem 47 linhas, incluindo os IDs 24 e 25, que não têm dados de sensor e serão descartados. O `microbes.csv` confirma 45 pessoas e 1.979 colunas binárias (presença/ausência), com riqueza entre algumas centenas e mil bactérias por pessoa. Essas tabelas só serão usadas na engenharia de atributos (seção 6).
""")

# =====================================================================
md(r"""
## 3. Limpeza e decisões *data-centric*

### 3.1 Carregamento unificado e harmonização da atividade física

A função `utils.load_all()` chama `load_participant(pid)` para cada um dos 45 participantes e devolve dois DataFrames longos com `participant_id`. O primeiro tem os sinais minuto a minuto e o segundo tem os registros de refeição. Além de normalizar nomes, ela faz duas coisas não triviais: mascara as lacunas longas dos CGMs (explicado acima) e converte a atividade física para uma unidade comum. A conversão precisa ser justificada, e fazemos isso a seguir.
""")

code(r"""
sig, refeicoes_brutas, fonte_mets = utils.load_all()
print(sig.shape, refeicoes_brutas.shape)
print(pd.Series(fonte_mets).value_counts())
sig.head()
""")

code(r"""
# Evidência: nos arquivos que têm METs E calorias, a razão kcal/MET é constante por pessoa
razoes = []
for pid in ids:
    d = pd.read_csv(utils._find_csv(pid)); d.columns = [c.strip() for c in d.columns]
    if "METs" in d and "Calories (Activity)" in d:
        r = d["Calories (Activity)"] / (d["METs"] / 10)
        razoes.append({"participante": pid, "kcal_por_MET_min": r.median(),
                       "desvio_relativo_%": 100 * r.std() / r.median(),
                       "corr_METs_kcal": d["METs"].corr(d["Calories (Activity)"]),
                       "menor_METs": d["METs"].min()})
razoes = pd.DataFrame(razoes)
razoes.describe().round(4)
""")

md(r"""
Nos 34 arquivos que têm as duas colunas, a correlação entre `METs` e `Calories (Activity)` é praticamente 1, e a razão kcal/MET por minuto é constante dentro de cada pessoa (desvio relativo quase nulo). Isso acontece porque o Fitbit calcula as calorias multiplicando a taxa metabólica basal da pessoa pelos METs. Além disso, o menor valor de `METs` é sempre 10, o que confirma a escala "METs × 10" (repouso = 1 MET). Daí vêm duas regras. Nos arquivos com `METs`, dividimos por 10. Nos 10 arquivos com `Intensity`, reconstruímos os METs dividindo as calorias de cada minuto pelo menor valor de calorias da pessoa, que corresponde ao repouso. Com isso **recuperamos METs contínuos para 44 dos 45 participantes**, em vez de jogar fora 10 pessoas ou usar a escala 0–3. O participante 7 só tem passos e ficará sem METs.
""")

code(r"""
pid_int = [p for p, f in fonte_mets.items() if f == "reconstruido_kcal"][0]
d = pd.read_csv(utils._find_csv(pid_int)); d.columns = [c.strip() for c in d.columns]
s = sig[sig.participant_id == pid_int]
fig, ax = plt.subplots(figsize=(7, 3.5))
sns.boxplot(x=d["Intensity"].values, y=s["mets"].values, ax=ax, color="#8ab17d", fliersize=1)
ax.set_title(f"Participante {pid_int}: METs reconstruídos vs. nível de intensidade do Fitbit")
ax.set_xlabel("Intensity (0 = sedentário ... 3 = muito ativo)"); ax.set_ylabel("METs reconstruídos")
plt.show()
""")

md(r"""
**O que podemos concluir deste gráfico?** Os METs reconstruídos crescem monotonicamente com o nível de intensidade do próprio Fitbit. No nível 0 (sedentário) ficam perto de 1 MET, e no nível 3 chegam a 6–12 METs. A reconstrução é coerente com a informação que já existia no arquivo e acrescenta resolução que a escala 0–3 não tinha.

### 3.2 Definição de "dia" e inventário participante × dia

Como as datas foram deslocadas de 365 a 720 dias para proteger a privacidade, a data civil não tem significado. O que importa é a posição relativa. Definimos `day_index = 0` como a data civil da instalação dos sensores e D1 como o primeiro dia civil completo, com fronteira à meia-noite. Todos os participantes começam no meio de um dia (entre 7h e 21h), então o dia 0 é sempre parcial: tem só algumas horas, inclui o período de aquecimento dos sensores (o Dexcom só começa a ler cerca de 1 hora depois do Libre) e, sobretudo, inclui a visita ao laboratório com refeições padronizadas do protocolo, ou seja, comportamento que não é "vida livre". Por isso **o dia 0 é descartado de todas as análises**. Usar meia-noite como fronteira, e não "24 horas desde a instalação", tem a vantagem de que "jantar", "noite" e "jejum" significam a mesma coisa para todo mundo.

Antes do inventário, limpamos as refeições (os detalhes estão na seção 3.5) para contar refeições reais por dia.
""")

code(r"""
refeicoes, log_ref = utils.clean_meals(refeicoes_brutas)
cob = utils.daily_coverage(sig, refeicoes)
cob = cob[cob.day_index >= 0]
cob.head()
""")

code(r"""
fig, axes = plt.subplots(1, 5, figsize=(20, 10), sharey=True)
dias = range(0, 13)
for ax, (col, titulo, fmt) in zip(axes, [("libre", "Libre (% do dia)", ".0%"), ("dexcom", "Dexcom (% do dia)", ".0%"),
                                          ("hr", "Frequência cardíaca", ".0%"), ("mets", "METs", ".0%"),
                                          ("refeicoes", "Nº de refeições", "d")]):
    m = cob.pivot(index="participant_id", columns="day_index", values=col).reindex(columns=dias)
    sns.heatmap(m, ax=ax, cmap="viridis" if col != "refeicoes" else "magma", vmin=0,
                vmax=1 if col != "refeicoes" else 7, cbar=False, linewidths=0.3, linecolor="white",
                annot=(col == "refeicoes"), fmt=".0f", annot_kws={"size": 6})
    ax.set_title(titulo); ax.set_xlabel("Dia relativo (0 = instalação)")
    ax.axvspan(1, 10, fill=False, ec="red", lw=1.5)
axes[0].set_ylabel("Participante")
fig.suptitle("Inventário: cobertura de cada sensor e refeições por participante × dia (retângulo vermelho = D1..D9)", y=1.0)
plt.tight_layout(); plt.show()
""")

md(r"""
**O que podemos concluir deste inventário?** Nos dias D1 a D9 (retângulo vermelho) a cobertura dos sensores é alta para quase todo mundo, e a maioria dos participantes registra de 3 a 5 refeições por dia. Depois do D9 a cobertura cai rapidamente: o protocolo durava cerca de 10 dias e o Dexcom G6 tem vida útil de 10 dias, então os dias 10 a 12 existem só para quem ficou mais tempo e com o Dexcom já desligado. Isso é uma ótima notícia para o enunciado, porque **o desenho do estudo coincide quase perfeitamente com D1–D9**. Também significa que a ideia de janelas deslizantes (D2–7 → D8–10) terá pouquíssimos exemplos; voltaremos a isso na formulação do problema.

Há exceções visíveis. O participante 7 tem só 7 dias de arquivo, cheios de buracos. O participante 18 tem um buraco de cerca de 9 dias sem nenhuma linha logo depois da instalação: todo o seu D1–D9 está vazio, e os dados reaparecem a partir do dia 10. Alguns participantes têm dias com frequência cardíaca muito baixa (por exemplo 32 e 34), provavelmente porque tiraram a pulseira. A tabela a seguir resume cada participante.
""")

code(r"""
LIMIAR = 0.70  # um dia é "utilizável" para um sensor se ele cobre >= 70% dos minutos
def resumo_participante(cob, sensor):
    c = cob[cob.day_index.between(1, 9)]
    ok = c.assign(ok=c[sensor] >= LIMIAR).pivot(index="participant_id", columns="day_index", values="ok")
    ok = ok.reindex(columns=range(1, 10)).fillna(False).astype(bool)
    return pd.DataFrame({f"dias_ok_{sensor}": ok.sum(axis=1),
                         f"D1a6_ok_{sensor}": ok.loc[:, 1:6].sum(axis=1),
                         f"D9_ok_{sensor}": ok[9]})
inv = (cob.groupby("participant_id").agg(dias_no_arquivo=("day_index", "max"))
         .join(resumo_participante(cob, "libre")).join(resumo_participante(cob, "dexcom"))
         .join(cob[cob.day_index.between(1, 9)].groupby("participant_id")["refeicoes"].mean().round(1).rename("refeicoes_por_dia"))
         .join(bio.set_index("participant_id")["grupo"]))
inv["fonte_mets"] = inv.index.map(fonte_mets)
inv
""")

# =====================================================================
md(r"""
### 3.3 Qual CGM usar como sensor principal?

Temos dois sensores medindo a mesma coisa em lugares diferentes: o Abbott FreeStyle Libre Pro no braço (15 min) e o Dexcom G6 Pro no abdômen (5 min). Misturar os dois seria um erro, então precisamos escolher um. Comparamos os dois em quatro critérios: cobertura, concordância entre si (correlação e Bland-Altman), defasagem temporal e, o mais importante, acurácia contra uma referência externa.
""")

code(r"""
cob19 = cob[cob.day_index.between(1, 9)]
print("Cobertura média D1..D9 — Libre: {:.1%} | Dexcom: {:.1%}".format(cob19.libre.mean(), cob19.dexcom.mean()))
print("Participantes com os 9 dias >= 70% — Libre:", (inv.dias_ok_libre == 9).sum(), "| Dexcom:", (inv.dias_ok_dexcom == 9).sum())
print("Participantes com D9 utilizável — Libre:", inv.D9_ok_libre.sum(), "| Dexcom:", inv.D9_ok_dexcom.sum())
""")

code(r"""
# Grade comum de 5 min, apenas D1..D9, minutos em que os dois sensores têm dado válido
par = sig[sig.day_index.between(1, 9) & (sig.timestamp.dt.minute % 5 == 0)].dropna(subset=["libre", "dexcom"])
r_global = par[["libre", "dexcom"]].corr().iloc[0, 1]
r_pessoa = par.groupby("participant_id").apply(lambda g: g.libre.corr(g.dexcom))
vies_pessoa = par.groupby("participant_id").apply(lambda g: (g.libre - g.dexcom).mean())
print(f"Correlação global Libre x Dexcom: {r_global:.3f}")
print(f"Correlação dentro de cada pessoa: mediana {r_pessoa.median():.3f} (mín {r_pessoa.min():.2f}, máx {r_pessoa.max():.2f})")
print(f"Viés (Libre - Dexcom) por pessoa: mediana {vies_pessoa.median():.1f} mg/dL; negativo em {(vies_pessoa < 0).sum()} de {len(vies_pessoa)}")

media = (par.libre + par.dexcom) / 2; dif = par.libre - par.dexcom
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].hexbin(par.dexcom, par.libre, gridsize=60, cmap="Blues", mincnt=1, bins="log")
axes[0].plot([40, 350], [40, 350], "r--", lw=1, label="identidade")
axes[0].set_xlabel("Dexcom (mg/dL)"); axes[0].set_ylabel("Libre (mg/dL)")
axes[0].set_title(f"Libre vs. Dexcom (r = {r_global:.2f})"); axes[0].legend()
axes[1].hexbin(media, dif, gridsize=60, cmap="Blues", mincnt=1, bins="log")
for y, ls in [(dif.mean(), "-"), (dif.mean() + 1.96 * dif.std(), "--"), (dif.mean() - 1.96 * dif.std(), "--")]:
    axes[1].axhline(y, color="#e76f51", ls=ls, lw=1.3)
axes[1].set_xlabel("Média dos dois sensores (mg/dL)"); axes[1].set_ylabel("Libre − Dexcom (mg/dL)")
axes[1].set_title(f"Bland-Altman: viés {dif.mean():.1f}, limites ±{1.96 * dif.std():.0f} mg/dL")
plt.tight_layout(); plt.show()
""")

md(r"""
**O que podemos concluir destes gráficos?** Os dois sensores sobem e descem juntos (correlação razoável), mas **não concordam no valor absoluto**. O Libre lê, em média, cerca de 30 mg/dL abaixo do Dexcom, e isso acontece em praticamente todos os participantes. Os limites de concordância do Bland-Altman são largos, de quase 50 mg/dL para cada lado, e o viés é aproximadamente constante ao longo de toda a faixa de glicose. No gráfico da esquerda também aparece uma "parede" horizontal em 40 mg/dL: o Libre Pro não registra valores abaixo disso e satura, mesmo quando o Dexcom marca 70–100. Isso é mais um sinal de que o Libre lê baixo. Na prática, a mesma pessoa no mesmo minuto pode estar "no alvo" por um sensor e "acima de 140" pelo outro. Isso confirma que é preciso escolher um sensor e nunca misturar os dois.
""")

code(r"""
# Defasagem: deslocamos o Libre de -30 a +30 min e vemos onde a correlação com o Dexcom é máxima
lags = range(-30, 31, 5)
res = []
for pid, g in sig[sig.day_index.between(1, 9)].groupby("participant_id"):
    g = g.set_index("timestamp")
    best = max(lags, key=lambda L: g["dexcom"].corr(g["libre"].shift(-L, freq="1min").reindex(g.index)))
    res.append(best)
lag_s = pd.Series(res)
print("Defasagem Libre→Dexcom que maximiza a correlação (min):"); print(lag_s.value_counts().sort_index().to_string())
""")

md(r"""
Na maioria dos participantes a melhor correlação aparece quando o Libre é atrasado em 5 a 10 minutos, ou seja, **o Dexcom (abdômen) responde alguns minutos depois do Libre (braço)**. Isso é compatível com a literatura, que aponta o braço como um local de resposta um pouco mais rápida. Mesmo assim, a defasagem é menor que a resolução de 15 minutos do Libre, e alguns minutos de atraso não mudam um iAUC de 2 horas. Ela não pesa na escolha. O critério decisivo é a acurácia. Para julgá-la precisamos de uma referência externa, e o `bio.csv` tem duas: as três glicemias de **ponta de dedo** (glicosímetro Contour), com horário, medidas no dia da instalação, e a **glicose de jejum de laboratório**.
""")

code(r"""
linhas = []
for _, r in bio.iterrows():
    s = sig[sig.participant_id == r.participant_id].set_index("timestamp")
    d0 = s.index.min().normalize()
    for k in (1, 2, 3):
        try:
            t = d0 + pd.to_timedelta(str(r[f"hora_ponta_dedo_{k}"]).strip() + ":00")
        except ValueError:
            continue
        if t in s.index:
            linhas.append({"participant_id": r.participant_id, "ponta_dedo": r[f"ponta_dedo_{k}"],
                           "libre": s.at[t, "libre"], "dexcom": s.at[t, "dexcom"]})
pd_ref = pd.DataFrame(linhas)

def metricas(x, col, ref):
    x = x.dropna(subset=[col, ref]); e = x[col] - x[ref]
    return pd.Series({"n": len(x), "viés": e.mean(), "MAE": e.abs().mean(), "MARD_%": 100 * (e.abs() / x[ref]).mean()})

pareado = pd_ref.dropna(subset=["libre", "dexcom"])
print("Contra a ponta de dedo (só os momentos em que os DOIS sensores tinham leitura):")
display(pd.DataFrame({c: metricas(pareado, c, "ponta_dedo") for c in ["libre", "dexcom"]}).T.round(1))

jejum = (sig[sig.day_index.between(1, 6) & sig.minuto_do_dia.between(180, 359)]
         .groupby("participant_id")[["libre", "dexcom"]].mean()
         .join(bio.set_index("participant_id")["glicose_jejum_lab"]))
print("Glicose média entre 3h e 6h (D1..6) contra a glicose de jejum do laboratório:")
display(pd.DataFrame({c: metricas(jejum, c, "glicose_jejum_lab") for c in ["libre", "dexcom"]}).T.round(1))
""")

md(r"""
**O que podemos concluir?** As duas referências contam a mesma história. Contra a ponta de dedo, os dois sensores têm erro absoluto parecido, mas em direções opostas: o Libre lê abaixo e o Dexcom lê acima. A amostra é pequena, porque no dia da instalação os sensores ainda estão aquecendo e muitas medidas de ponta de dedo caem antes da primeira leitura. Contra a glicose de jejum do laboratório, que é a medida padrão-ouro usada no diagnóstico, o Dexcom fica bem mais próximo do que o Libre. O Libre subestima o jejum em mais de 25 mg/dL, o que é compatível com relatos na literatura de que o Libre Pro de primeira geração lê baixo.

**Decisão: usamos o Dexcom G6 como sensor principal.** As justificativas são quatro. (1) A cobertura no D1–D9 é equivalente à do Libre (inclusive no D9, que é o dia do alvo), então a hipótese do enunciado de escolher pelo sensor de melhor cobertura não desempata. (2) O Dexcom concorda melhor com a glicose de laboratório. (3) Ele tem resolução de 5 minutos, três vezes melhor que a do Libre. Isso é essencial para medir picos pós-prandiais, que o Libre suaviza. (4) Os limiares clínicos que usaremos depois (70–140 e 180 mg/dL) foram definidos para valores de glicose sem viés, e com o Libre eles classificariam muita gente como "no alvo" só pelo viés do sensor. O Libre fica como verificação de robustez: se uma conclusão importante só aparecer com um dos sensores, vamos desconfiar dela.

### 3.4 Reamostragem para uma grade regular de 5 minutos

Com o Dexcom escolhido, a grade natural é de 5 minutos, que é a taxa real do sensor. Em cada participante, a série de 1 minuto (já com as lacunas acima de 30 min mascaradas) é reamostrada pela média em janelas de 5 minutos. HR e METs entram na mesma grade, também pela média. O resultado é a tabela `cgm5`, base de todas as análises seguintes.
""")

code(r"""
cgm5 = (sig[sig.day_index >= 1]
        .set_index("timestamp")
        .groupby("participant_id")[["dexcom", "libre", "hr", "mets"]]
        .resample("5min").mean()
        .reset_index()
        .rename(columns={"dexcom": "glicose"}))
dia0 = sig.groupby("participant_id")["timestamp"].min().dt.normalize()
cgm5["day_index"] = (cgm5.timestamp.dt.normalize() - cgm5.participant_id.map(dia0)).dt.days
cgm5["minuto_do_dia"] = cgm5.timestamp.dt.hour * 60 + cgm5.timestamp.dt.minute
print(cgm5.shape); print(f"{cgm5.glicose.isna().mean():.1%} das janelas de 5 min sem glicose válida (D1 em diante)")
cgm5.head()
""")

# =====================================================================
md(r"""
### 3.5 Refeições

O enunciado sugeria multiplicar os macros pela fração consumida (`Amount Consumed`). Antes de fazer isso, olhamos o que essa coluna realmente contém.
""")

code(r"""
ac = refeicoes_brutas.groupby("participant_id")["qtd_consumida"].agg(
    lambda s: ", ".join(f"{v:g}" for v in s.dropna().value_counts().index[:5]))
print("Valores mais comuns de Amount Consumed por participante (amostra):")
print(ac.iloc[[0, 2, 6, 15, 17, 22, 29, 33, 41]].to_string())
""")

code(r"""
def kcal_dia(df, fator):
    return (df["calorias"] * fator).groupby([df.participant_id, df.day_index]).sum().groupby("participant_id").median()
rb = refeicoes_brutas[refeicoes_brutas.day_index.between(1, 9)]
a = rb["qtd_consumida"]
fator = np.where(a.isna(), 1, np.where(a <= 10, a, a / 100))  # 1,2,3 = porções; 100, 200 = %
comp = pd.DataFrame({"sem_multiplicar": kcal_dia(rb, 1), "multiplicando": kcal_dia(rb, fator)})
print(comp.describe().round(0))
print("\nParticipantes com mediana > 3500 kcal/dia se multiplicarmos:", comp.index[comp.multiplicando > 3500].tolist())
zeros = rb[a == 0]
print(f"\nRegistros com Amount Consumed = 0: {len(zeros)}; destes, {(zeros[utils.MACROS].fillna(0).sum(axis=1) == 0).mean():.0%} já têm macros zerados")
""")

md(r"""
**O que podemos concluir?** A coluna `Amount Consumed` não é uma fração de 0 a 1. Ela mistura três codificações conforme o participante: porcentagens (100, 75, 50), número de porções (1, 2, 3) e porcentagens acima de 100 (200, 300, até 900). Testamos as duas hipóteses: os macros registrados são por porção e precisam ser multiplicados, ou os macros já correspondem ao que foi comido. O primeiro teste é a ingestão diária. Multiplicando, a dispersão entre pessoas dobra e quatro participantes passam a ter medianas acima de 3.500 kcal por dia (até 6.500), o que é implausível para adultos em vida livre. Sem multiplicar, todos ficam entre 1.200 e 3.500 kcal. O segundo teste é ainda mais forte: quando `Amount Consumed = 0` (a pessoa diz que não comeu), os macros **já estão zerados** em 72% dos casos. Se os macros fossem por porção, eles estariam preenchidos e o zero viria só da multiplicação. **Decisão: não multiplicamos os macros pela coluna `Amount Consumed`**, porque tudo indica que a estimativa nutricional já considera a quantidade consumida. Isso contradiz o enunciado, mas, como combinado, confiamos nos dados.

As outras decisões sobre refeições estão em `utils.clean_meals`. Os tipos foram padronizados, porque o arquivo tinha 10 grafias diferentes ("dinner", "Dinner", "Snacks", "snack 1"...). Removemos os registros com todos os macros iguais a zero (fotos de água, café puro ou comida não consumida, que não têm efeito glicêmico). Também agrupamos os registros feitos a menos de 10 minutos um do outro, que são itens da mesma refeição fotografados separadamente, num único **evento alimentar**. O tipo do evento é o de maior "peso" entre os itens (jantar > almoço > café > lanche). Não havia duplicatas exatas nem refeições sem tipo.

Por fim, o `describe()` dos macros denunciou valores impossíveis: refeições com 1.000 a 2.830 g de fibra, às vezes com mais fibra que carboidrato. No rótulo nutricional americano a fibra faz parte do carboidrato, então isso é erro de digitação. Esses valores de fibra viraram faltantes; o restante da refeição foi mantido. Também aplicamos a **checagem de Atwater**: 4 kcal/g de carboidrato e proteína e 9 kcal/g de gordura devem somar algo próximo das calorias declaradas. A mediana da razão é 1,00, o que mostra que no geral os registros são coerentes. As poucas refeições fora da faixa de 0,5 a 2 foram marcadas na coluna `macro_inconsistente` para decidirmos depois se entram no modelo de nível refeição.
""")

code(r"""
print(log_ref)
print(refeicoes.tipo.value_counts())
refeicoes[utils.MACROS].describe().round(1)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ordem = ["cafe", "almoco", "jantar", "lanche"]
nomes = {"cafe": "Café", "almoco": "Almoço", "jantar": "Jantar", "lanche": "Lanche"}
r9 = refeicoes[refeicoes.day_index.between(1, 9)].copy()
r9["hora"] = r9.timestamp.dt.hour + r9.timestamp.dt.minute / 60
for t in ordem:
    sns.kdeplot(r9.loc[r9.tipo == t, "hora"], ax=axes[0], label=nomes[t], fill=True, alpha=0.25, bw_adjust=0.6)
axes[0].set_xlabel("Hora do dia"); axes[0].set_title("Horário das refeições por tipo"); axes[0].legend()
sns.boxplot(data=r9.assign(tipo=r9.tipo.map(nomes)), x="tipo", y="carbo", order=[nomes[t] for t in ordem],
            ax=axes[1], color="#a8dadc", fliersize=2)
axes[1].set_xlabel(""); axes[1].set_ylabel("Carboidrato (g)")
axes[1].set_title("Carboidrato por tipo de refeição")
axes[2].hist(r9.groupby(["participant_id", "day_index"]).calorias.sum(), bins=40, color="#457b9d")
axes[2].set_xlabel("kcal registradas no dia"); axes[2].set_ylabel("nº de participante-dias")
axes[2].set_title("Calorias diárias registradas")
plt.tight_layout(); plt.show()
""")

md(r"""
**O que podemos concluir destes gráficos?** Os tipos de refeição fazem sentido temporal: o café se concentra entre 7h e 10h, o almoço entre 11h e 14h e o jantar entre 17h e 21h. Os lanches aparecem espalhados pelo dia todo, inclusive tarde da noite. O almoço e o jantar carregam mais carboidrato que o café e os lanches. A distribuição de calorias diárias tem uma cauda à esquerda, com dias de menos de 800 kcal. Esses dias são, quase certamente, **subnotificação** (a pessoa esqueceu de fotografar algo), e não jejum. Esse é um limite importante de qualquer dado alimentar autorrelatado. Não removemos esses dias agora, mas marcaremos os que têm menos de 2 refeições ou menos de 800 kcal como "dieta suspeita" ao construir os atributos de comportamento.

### 3.6 Quem entra no estudo?

Para o problema do enunciado, um participante precisa ter histórico (D1–6), comportamento observado (D7–9) e o alvo (D9). Usamos a seguinte regra: o participante entra se tiver **D9 com pelo menos 70% de cobertura do Dexcom** e **pelo menos 5 dos 6 dias D1–6 com 70% de cobertura**. Exigir os 9 dias perfeitos jogaria fora pessoas por causa de uma tarde sem sensor. Aceitar um D9 incompleto, por outro lado, tornaria o alvo pouco confiável, já que uma média de 8 horas de glicose não representa um dia inteiro.
""")

code(r"""
inv["incluido"] = inv.D9_ok_dexcom & (inv.D1a6_ok_dexcom >= 5)
excluidos = inv[~inv.incluido]
print(f"Incluídos: {inv.incluido.sum()} de {len(inv)}")
print(inv.loc[inv.incluido, "grupo"].value_counts().rename(index=NOMES_GRUPO).to_string())
excluidos[["dias_no_arquivo", "D1a6_ok_dexcom", "D9_ok_dexcom", "D9_ok_libre", "grupo"]]
""")

md(r"""
Ficam de fora três participantes. O 7 tem apenas 7 dias de arquivo, o 18 não tem nenhum dado no D1–D9 e o 26 perdeu o Dexcom nos dias 5 e 6. Para eles, o Libre poderia em princípio substituir o Dexcom. Não fazemos isso porque o viés de cerca de 30 mg/dL entre os sensores colocaria essas pessoas numa escala diferente das demais. Eles continuam úteis no **modelo de nível refeição** (seção 5), que só precisa das curvas pós-prandiais, e não de um D9 completo.

### 3.7 Salvando os dados processados
""")

code(r"""
cgm5.to_parquet("data/processed/cgm5.parquet", index=False)
refeicoes.to_parquet("data/processed/refeicoes.parquet", index=False)
bio.to_parquet("data/processed/bio.parquet", index=False)
inv.reset_index().to_parquet("data/processed/inventario.parquet", index=False)
print("ok:", sorted(os.listdir("data/processed")))
""")

md(r"""
### 3.8 Diário de decisões sobre os dados

Este diário reúne, em um só lugar, todas as decisões de limpeza tomadas acima. Ele serve de roteiro para a apresentação.

**Arquivos e identificação.** Existem 45 participantes, e não 49: os IDs 24, 25, 37 e 40 não existem. Todas as pastas desta versão seguem o padrão `CGMacros-0XX`, mas o carregador aceita variações. O ZIP não traz dicionários de dados, então todo significado de coluna foi deduzido e validado com os próprios dados. Os nomes de coluna foram normalizados (espaços sobrando, índice `Unnamed: 0`, ordem trocada).

**Taxa de amostragem dos CGMs.** O arquivo tem grade de 1 minuto, mas o Libre e o Dexcom foram interpolados linearmente a partir de leituras de 15 e 5 minutos. Recuperamos as leituras reais pela segunda diferença e desfizemos a interpolação em lacunas longas (mais de 45 min no Libre e mais de 30 min no Dexcom), porque ela escondia cerca de 500 horas de dado inexistente só no Libre. Lacunas curtas continuam interpoladas.

**Atividade física.** Os METs do Fitbit vêm multiplicados por 10 e foram divididos por 10. Nos 10 participantes que só têm `Intensity`, os METs foram reconstruídos a partir das calorias de atividade, que são exatamente proporcionais aos METs. O participante 7 só tem passos e fica sem METs.

**Libre.** O Libre satura em 40 mg/dL e lê cerca de 30 mg/dL abaixo do Dexcom; o Dexcom responde 5–10 min depois do Libre.

**Dia relativo.** O dia 0 é a data civil da instalação, sempre parcial e com refeições padronizadas de laboratório, e foi descartado. D1 é o primeiro dia civil completo, com fronteira à meia-noite. O desenho do estudo cobre D1–D9 em quase todos os participantes, e os dias 10 em diante são raros e quase sem Dexcom.

**Sensor principal.** Escolhemos o Dexcom G6: tem cobertura equivalente, resolução 3 vezes maior e concorda melhor com a glicose de laboratório, enquanto o Libre lê cerca de 30 mg/dL abaixo. Os dois nunca são misturados. A grade de trabalho é de 5 minutos, pela média.

**Refeições.** Os macros **não** são multiplicados por `Amount Consumed`: a coluna mistura porcentagens e porções, a multiplicação gera ingestões implausíveis e os registros com consumo zero já têm macros zerados. Os tipos foram padronizados em café, almoço, jantar e lanche. Removemos os 43 registros com todos os macros zerados e agrupamos os itens a menos de 10 minutos um do outro em um evento alimentar. A fibra impossível (maior que o carboidrato ou acima de 60 g) virou faltante, e as refeições que falham na checagem de Atwater foram marcadas. Dias com menos de 800 kcal ou menos de 2 refeições serão marcados como possível subnotificação.

**Dados clínicos.** O grupo clínico não vem no `bio.csv` e foi reconstruído pela HbA1c com os cortes da ADA, o que reproduz os 15/16/14 da documentação. Peso e altura foram convertidos de libras e polegadas. O LDL, o VLDL e a razão colesterol/HDL do participante com triglicerídeos de 1150 serão tratados como faltantes, porque o cálculo não é válido nesse caso. Os escores Viome já vêm como 1/2/3, sem documentação do sentido da escala.

**Inclusão.** Para o modelo do dia entram 42 participantes, 14 de cada grupo clínico: os que têm D9 coberto em pelo menos 70% e pelo menos 5 dos 6 dias de histórico com a mesma cobertura. Saem o 7 (só 7 dias de arquivo), o 18 (buraco de 9 dias) e o 26 (Dexcom falhou em D5–D6). Todos os participantes entram no modelo de nível refeição.
""")

import os as _os
for _part in ["part2.py", "part3.py", "part4.py", "part5.py"]:
    if not _os.path.exists(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _part)): continue
    exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _part)).read())

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, NB_PATH)
print("notebook escrito:", NB_PATH, len(cells), "células")
