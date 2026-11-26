T["s5"] = r"""
## 5. Formulação do problema

### 5.1 Um recomendador baseado em modelo

O CGMacros é observacional, a não ser pelo cardápio padronizado: ninguém recebeu a instrução "caminhe depois do jantar" para vermos o que acontecia. Por isso não podemos construir um recomendador do tipo "pessoas parecidas com você que fizeram X melhoraram". O sistema é **baseado em modelo**, em duas fases. Na primeira, aprendemos uma função $\hat{y} = f(\text{histórico}, \text{comportamento})$ que prevê a glicose de um dia futuro. Na segunda, para uma pessoa nova, procuramos dentro de um conjunto de comportamentos realistas e seguros aquele que minimiza $\hat{y}$ do D9. A qualidade da recomendação depende de duas coisas: o modelo precisa prever bem e precisa reagir ao comportamento na direção certa. A Etapa 7 avalia as duas.

### 5.2 O que é controlável e o que não é

As variáveis se dividem em dois grupos com papéis diferentes. O **contexto** é o que a pessoa não muda nos próximos três dias. Vem do D1–6 e do `bio.csv`: o nível e a variabilidade da glicose, a glicose noturna e de jejum, a assinatura glicêmica pessoal (quanto ela sobe por grama de carboidrato, quanto a proteína a protege, se o café da manhã é o seu ponto fraco), além de HbA1c, HOMA-IR, IMC e microbioma. O **comportamento** é o que o recomendador pode mexer no D7–9: quais refeições comer, a quantidade e a distribuição de carboidrato, proteína, gordura e fibra ao longo do dia, o horário do jantar, os lanches e a atividade física, principalmente logo depois das refeições. A exploração da seção 4 mostrou que o comportamento precisa ser descrito **em relação ao próprio histórico da pessoa** ("ela comeu 40 g de carboidrato a mais que o seu normal"), porque comparações entre pessoas são confundidas pela causalidade reversa (quem tem diabetes come menos carboidrato).

### 5.3 O alvo

Antes de escolher, comparamos quatro candidatos a alvo do D9 com a mesma régua: quanto cada um é previsível pelo histórico e quanto ele se relaciona com a glicose média.
"""

T["s5_alvo"] = r"""
**O que podemos concluir desta tabela?** A glicose média e o tempo no alvo de 70–140 são praticamente a mesma informação (r = −0,90) e são igualmente previsíveis pelo histórico (r = 0,93). A glicose noturna é um pouco menos previsível e mede algo diferente: depende do jantar de ontem e do metabolismo basal, não do dia todo. A soma dos iAUC do dia é a mais ruidosa (o baseline erra 60% do desvio padrão), porque depende de quantas refeições foram registradas e de quantas tiveram glicose válida, e mede só as subidas, sem o nível de base.

**Escolha.** O alvo principal é a **glicose média do D9**, que é o que o enunciado pede ("reduzir a glicose no D9") e a medida mais estável. Seguindo a conclusão da seção 4.8, o modelo aprende o **desvio** em relação à média do D1–6 da própria pessoa, `y_delta = média(D_alvo) − média(D1..6)`. Prever o desvio ou o valor absoluto dá o mesmo erro em mg/dL, já que um é o outro menos uma constante conhecida. A diferença é que o desvio obriga o modelo a explicar o que muda de um dia para outro, que é justamente o que o comportamento pode alterar. O **tempo no alvo 70–140 do dia** é a saída auxiliar da rede neural: é clinicamente interpretável, fortemente ligado ao alvo principal e funciona como uma regularização, como na saída auxiliar vista na aula de RNA.

### 5.4 Dois níveis de modelo

Com 42 participantes, uma linha por pessoa é pouquíssimo para qualquer modelo flexível. Usamos então dois níveis, que se conectam. O **modelo de resposta à refeição** tem cerca de 1.500 exemplos e prevê o iAUC de 2 h de uma refeição a partir dos seus macros, do horário, da glicose pré-refeição, da atividade nos 60 minutos seguintes e da assinatura pessoal. É onde há volume para redes neurais, e é o único lugar onde se pode aprender o efeito de trocar o café ou o almoço, já que no D7–9 observado essas refeições eram iguais para todos. O **modelo do dia** prevê `y_delta` a partir do contexto, do comportamento do dia e da **soma das respostas previstas pelo modelo de refeição** para as refeições daquele dia (menos a soma típica da pessoa no histórico). Esse atributo-ponte é o que permite ao modelo do dia "enxergar" uma troca de cardápio.

### 5.5 Aumento de dados

A ideia original de janelas deslizantes (D2–7 → D8–10) não é viável: quase ninguém tem dados depois do D9 (seção 3.2). Em vez disso, usamos **três alvos por participante: D7, D8 e D9**, sempre com o histórico fixo em D1–6, que é exatamente a informação disponível na tarefa. Cada alvo usa o comportamento do próprio dia e do dia anterior. Isso triplica os exemplos (42 → 126) sem nenhum vazamento temporal, porque nenhum atributo usa glicose observada depois do D6. Os três dias também tiveram cardápios diferentes, o que dá ao modelo do dia alguma variação no café e no almoço. Como o enunciado é sobre o D9, **todas as métricas finais são calculadas só nas linhas do D9**, e as linhas do D7 e do D8 servem apenas como dados extras de treino. Na seção 8 verificamos se esse aumento ajuda de fato.
"""

T["s6"] = r"""
## 6. Engenharia de atributos

### 6.0 Conjunto de teste primeiro

No *DataCentric*, o conjunto de teste é criado no Passo 2, antes de qualquer combinação de atributos, para que nenhuma decisão seja influenciada por ele. Fazemos o mesmo, com duas adaptações ao nosso problema. A divisão é **por participante**: todas as linhas e refeições de uma pessoa ficam do mesmo lado, senão o modelo poderia "decorar" a pessoa. E ela é **estratificada pelo grupo clínico**, a mesma ideia do `income_cat` da aula. Separamos 9 dos 42 participantes (3 de cada grupo). Tudo que é ajustado com dados de várias pessoas (coeficientes populacionais da assinatura, decomposição do microbioma, imputadores e escaladores) usa apenas o treino.
"""

T["s6_split"] = r"""
Os três participantes excluídos do modelo do dia (7, 18 e 26) ficam no treino do modelo de nível refeição, onde suas refeições continuam úteis.
"""

T["s61"] = r"""
### 6.1 Métricas de CGM do histórico (D1–6)

Para cada dia calculamos, com `utils.metricas_dia`: média, desvio padrão e coeficiente de variação; tempo no alvo (70–140 e 70–180) e acima de 180; MAGE, a amplitude média das excursões maiores que um desvio padrão, que mede "montanhas-russas"; glicose de jejum estimada (média das 3h às 6h); o fenômeno do alvorecer (média das 5h–7h menos a média das 2h–4h); e glicose noturna (0h–6h). Também calculamos a frequência cardíaca de repouso, como o percentil 5 da frequência noturna, e três medidas de atividade: METs médios, minutos ativos (≥ 3 METs) e minutos sedentários acordado (< 1,5 MET entre 7h e 23h). Depois agregamos os dias do histórico pela média, pela tendência linear ao longo dos 6 dias (a pessoa está melhorando ou piorando?), por uma média ponderada que dá mais peso aos dias recentes e pelo valor do último dia.
"""

T["s61_resp"] = r"""
A tendência mediana ao longo do histórico é próxima de zero (+0,7 mg/dL por dia), o que confirma o que vimos na seção 4.8: em geral as pessoas não estão melhorando nem piorando durante o estudo. O alvorecer tem mediana negativa, porque a glicose cai entre a madrugada e o amanhecer na maioria das pessoas, mas varia muito (de −37 a +19 mg/dL). Os casos positivos são os que têm o fenômeno do alvorecer de fato.
"""

T["s62"] = r"""
### 6.2 Atributos das refeições

Assim como a aula combinou `total_rooms` e `households` em `rooms_per_household`, combinamos os macros em quantidades com sentido fisiológico. O **carboidrato líquido** (carboidrato − fibra) é o que de fato vira glicose. A **razão carboidrato/fibra** mede quão "refinada" é a refeição. A **razão (proteína + gordura)/carboidrato** mede o "amortecimento" que vimos no experimento dos cafés. A **fração calórica do carboidrato** completa o quadro. A esses somamos o horário (manhã e noite), a glicose pré-refeição e sua tendência nos 30 min anteriores (subindo ou descendo), os METs nos 60 min seguintes e o carboidrato de outras refeições próximas. A fibra que tinha virado faltante por erro de digitação foi imputada com a mediana da própria pessoa para aquele tipo de refeição. Também calculamos o **tempo de retorno**, os minutos até a curva voltar a menos de 20% do pico.
"""

T["s63"] = r"""
### 6.3 Assinatura glicêmica personalizada

Este é provavelmente o atributo mais valioso do trabalho. A seção 4.6 mostrou que a mesma refeição causa respostas até 11 vezes diferentes em pessoas diferentes, e que essa resposta se repete (ρ ≈ 0,7). Um modelo que só conhece os macros e o grupo clínico nunca vai saber que o participante 2, "saudável", reage ao carboidrato mais que qualquer diabético. Precisamos descrever *como esta pessoa responde à comida* com números, usando apenas o D1–6.

A ideia é ajustar, para cada pessoa, a regressão iAUC ~ carboidrato + fibra + proteína + gordura + manhã. O problema é que cada pessoa tem só 20 a 35 refeições no histórico, e uma regressão de 5 coeficientes com tão poucos pontos é muito instável. A solução vem da estatística bayesiana empírica e é muito parecida com a regularização Ridge: puxamos os coeficientes de cada pessoa em direção aos da população. Minimizamos

$$\|y - a - Xb\|^2 + \lambda\,\|(b - b_{pop}) \odot s\|^2,$$

em que $b_{pop}$ são os coeficientes estimados com efeito fixo de participante nos dados de treino, $s$ é a escala de cada variável e $\lambda = 10$ significa que "a população vale 10 refeições de evidência". Quem tem poucas refeições fica perto da média da população, e quem tem muitas e um padrão claro se afasta dela. Somamos a esses cinco coeficientes medidas mais simples e robustas: o iAUC mediano por grama de carboidrato, o pico médio, o tempo médio até o pico e de retorno, e o **fator de resposta**. Esse último aproveita o cardápio padronizado: para cada refeição padronizada que a pessoa comeu, comparamos o iAUC dela com a mediana das outras pessoas *para a mesma refeição* (em escala log) e tiramos a média. É um "multiplicador pessoal" sem nenhuma confusão com o tipo de comida.
"""

T["s63_resp"] = r"""
**A assinatura funciona?** Este é o teste mais importante da seção. A assinatura foi calculada **só com o D1–6** e comparada com a resposta real às refeições do **D7–9**, que ela nunca viu. O iAUC mediano por grama (ρ = 0,71), o pico médio (0,70) e o fator de resposta (0,67) preveem bem a resposta futura, muito melhor que a HbA1c (0,41), que é o marcador clínico tradicional. Ou seja, **seis dias de CGM dizem mais sobre como alguém vai reagir à comida do que o exame de sangue que define o diagnóstico**. É a justificativa quantitativa para um sistema personalizado. Na tabela por grupo, o DM2 tem a maior sensibilidade ao carboidrato e, principalmente, um efeito "manhã" enorme (cerca de 2.100 de iAUC extra de manhã, contra 500 no grupo saudável), o que reproduz no nível individual o que vimos na seção 4.4.

Para usar a assinatura no modelo de refeição sem vazamento, cada refeição do D1–6 recebe uma assinatura calculada **sem ela mesma** (*leave-one-out*). Caso contrário, o modelo veria uma "assinatura" que já contém a resposta que deve prever.
"""

T["s64"] = r"""
### 6.4 Atributos estáticos do `bio.csv`

Além de idade, sexo (one-hot), IMC, HbA1c, glicose e insulina de jejum, criamos dois índices clássicos de resistência à insulina. O **HOMA-IR** é glicose de jejum × insulina de jejum / 405, e a **razão triglicerídeos/HDL** é um marcador indireto bem estabelecido. O grupo clínico entra de duas formas, para os modelos testarem: one-hot, como fazemos com categorias nominais, e ordinal (0, 1, 2), porque aqui existe de fato uma ordem (saudável < pré-diabetes < DM2), ao contrário do `ocean_proximity` da aula.
"""

T["s64_resp"] = r"""
Os dois índices crescem do grupo saudável para o DM2, como esperado. O HOMA-IR mediano mais que dobra (2,0 → 5,1) e a razão TG/HDL vai de 1,6 a 3,8. Valores acima de cerca de 2,5 e 3, respectivamente, costumam indicar resistência à insulina.
"""

T["s65"] = r"""
### 6.5 Microbioma e saúde intestinal

São 1.979 colunas binárias para 45 pessoas: usadas diretamente, qualquer modelo encontraria padrões por acaso. Antes de reduzir, resolvemos uma pendência da seção 2. Os 22 escores Viome vêm como 1, 2 e 3, e não sabemos se 1 significa "Good" ou "Not Optimal". Usamos duas checagens indiretas.
"""

T["s65_dir"] = r"""
As duas checagens apontam na mesma direção. Se 3 fosse "Good", o escore de diversidade deveria crescer com a riqueza medida, mas a correlação é negativa (−0,22). E o escore de "aptidão metabólica" deveria cair com a HbA1c, mas a correlação é positiva (+0,34). A interpretação mais coerente é **1 = Good, 2 = Average, 3 = Not Optimal**, isto é, número maior significa pior. As correlações são fracas e esta é uma inferência, não uma certeza; registramos isso como limitação. Para a modelagem o sentido exato importa pouco, porque a escala é **ordinal** e mantemos a ordem 1 < 2 < 3. Aqui o `OrdinalEncoder` (ou manter os números) é a escolha certa, ao contrário do `ocean_proximity` da aula: "Good < Average < Not Optimal" tem ordem real, enquanto "INLAND" e "NEAR BAY" não têm.

A redução fica assim. Do microbioma tiramos a **riqueza** (número de bactérias presentes) e 3 componentes de **SVD truncado**, a versão do PCA para matrizes esparsas e binárias. Dos escores Viome tiramos um **índice médio** e 2 componentes. Os SVDs são ajustados só com os participantes de treino. O participante 48 tem as 1.979 colunas zeradas, o que indica exame ausente e não "nenhuma bactéria", e seus atributos de microbioma viram faltantes.
"""

T["s65_resp"] = r"""
Os três componentes do microbioma explicam cerca de 45% da variância das 1.979 colunas, uma compressão razoável. Na seção 8 testamos o modelo com e sem esses atributos.
"""

T["s66"] = r"""
### 6.6 Comportamento diário e montagem do conjunto do nível dia

Para cada participante-dia, `utils.comportamento_dia` resume o comportamento. Na alimentação, ela calcula os totais de macros, o carboidrato líquido, a fração calórica do carboidrato, o carboidrato do jantar e sua fração no dia, o horário do jantar, o indicador de jantar tardio (após 20h), o carboidrato dos lanches, o número de refeições, o intervalo médio entre elas e o jejum noturno (da última refeição de ontem à primeira de hoje). Na atividade, ela calcula os METs médios após as refeições principais, os METs médios do dia e os minutos ativos e sedentários. **A mesma função vai gerar os atributos dos planos do recomendador.** Isso garante que o modelo veja, para um plano hipotético, exatamente o mesmo tipo de número que viu nos dados reais.

Cada amostra do modelo do dia (participante × dia-alvo ∈ {D7, D8, D9}) recebe quatro blocos de atributos. O primeiro é o histórico de CGM (prefixo `h_`). O segundo é o comportamento médio do histórico (`hc_`). O terceiro é o comportamento do dia-alvo **menos** a média do histórico (`d_`), mais alguns atributos do dia anterior também em relação ao histórico (`ontem_`). O quarto reúne a assinatura (`sig_`), os estáticos e o microbioma. A média do histórico exclui os dias marcados como "dieta suspeita" (menos de 2 refeições ou menos de 800 kcal), para que um dia de subnotificação não distorça o "normal" da pessoa.
"""

T["s66_resp"] = r"""
O conjunto do nível dia tem 126 linhas (42 participantes × 3 dias-alvo) e 94 colunas: 99 linhas no treino e 27 no teste. O atributo-ponte com a resposta prevista pelo modelo de refeição será acrescentado na seção 8, depois que o modelo de refeição for treinado, porque ele depende desse modelo.
"""

T["s67"] = r"""
### 6.7 Correlação com o alvo (Passo 3 da aula)

Como no Passo 3 da aula, olhamos a correlação de cada atributo com o alvo. A análise de importância com *permutation importance*, que mostra quais atributos o modelo de fato usa, vem na seção 8.
"""

T["s67_resp"] = r"""
**O que podemos concluir deste gráfico?** Os atributos mais correlacionados com o desvio do dia não são de comportamento: são de contexto. Quem tem histórico mais alto e mais variável (glicose média, desvio padrão, MAGE e HbA1c altos, pico médio alto) tende a ter um desvio **negativo** nos dias D7–9, isto é, glicose abaixo da própria média. Há duas explicações, e as duas importam. A primeira é a **regressão à média**: quem tem dias muito variáveis tem mais chance de cair abaixo da média num dia qualquer. A segunda é o **cardápio**: o D7 e o D9 tiveram cafés de carboidrato moderado ou baixo (o do D9 é o menor de todos, 24 g), e são justamente os "grandes respondedores" que mais se beneficiam de um café leve. Por isso os atributos de contexto não estão competindo com o comportamento. Eles dizem **quanto** o comportamento vai afetar aquela pessoa, uma interação que modelos de árvores e redes conseguem capturar e uma regressão linear simples não.

Entre os atributos de comportamento, os sinais têm a direção fisiológica esperada, embora com correlações modestas. Mais fração de calorias vindas do carboidrato (`d_frac_kcal_carbo`) e mais carboidrato ontem (`ontem_carbo`, `ontem_carbo_jantar`) acompanham um desvio positivo. Isso confirma, com atributos construídos, o que a seção 4.7 mostrou: o efeito do comportamento sobre a glicose média do dia existe, mas é pequeno perto da variação entre pessoas.
"""
