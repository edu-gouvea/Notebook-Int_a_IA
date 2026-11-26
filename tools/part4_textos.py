T["s7"] = r"""
## 7. Divisão dos dados por participante e baselines

### 7.1 Validação cruzada por participante

O conjunto de teste (9 participantes) já foi separado na seção 6.0 e só será usado uma vez, no fim. Para comparar modelos e escolher hiperparâmetros usamos validação cruzada nos 33 participantes de treino, como o `cross_val_score` da aula, com uma diferença essencial. Os *folds* são formados por **participantes** (`StratifiedGroupKFold`, 5 folds, estratificado pelo grupo clínico), e não por linhas. Se as três linhas (D7, D8, D9) de uma pessoa pudessem cair em folds diferentes, o modelo veria a pessoa no treino e seria avaliado nela mesma, o que daria um erro otimista e falso. Pelo mesmo motivo, o imputador e o escalador ficam dentro de um `Pipeline` e são reajustados em cada fold só com os dados de treino daquele fold. As métricas são o MAE e o RMSE em mg/dL, **calculados apenas nas linhas do D9**, que é o que o enunciado pede. A função `display_scores` é a mesma da aula.

### 7.2 Baselines obrigatórios

Sem baselines os números de erro não significam nada. Um MAE de 6 mg/dL é bom ou ruim? Depende de quanto um método trivial consegue. Usamos três baselines. O primeiro diz que "o D9 é igual à média do D1–6 da própria pessoa" (desvio previsto = 0). O segundo diz que "o D9 é igual ao D6". O terceiro é uma regressão linear com só quatro atributos (média do histórico, HbA1c, carboidrato e METs do dia).
"""

T["s7_resp"] = r"""
**O que podemos concluir?** Nos 33 participantes de treino, o baseline 1 erra em média 6,9 mg/dL no D9, um pouco menos que os 7,6 da seção 4.8, porque o conjunto é outro. Repetir o D6 é bem pior (8,9) e muito mais instável entre folds (desvio padrão de 5,8, contra 1,8), porque um único dia carrega muito ruído. A regressão linear com quatro atributos melhora um pouco (6,4). **A meta dos modelos é ficar abaixo de ~6,9 mg/dL, de forma consistente entre os folds.**
"""

T["s81"] = r"""
## 8. Modelos

### 8.1 Modelo de resposta à refeição (nível refeição)

O alvo é o iAUC de 2 h de cada refeição válida (sem macros inconsistentes), e o conjunto tem cerca de 1.170 refeições de 36 participantes de treino. Os atributos estão divididos em dois blocos, que serão as duas entradas da rede neural. O bloco **A (pessoa)** reúne a assinatura glicêmica e os dados clínicos. O bloco **B (refeição)** reúne os macros e suas combinações, o horário, o tipo, se a refeição é padronizada, a glicose pré-refeição e sua tendência, os METs nos 60 minutos seguintes e as refeições próximas. Comparamos os mesmos algoritmos da aula com validação cruzada por participante.
"""

T["s81_resp"] = r"""
**O que podemos concluir?** Vários pontos aparecem, e todos são defensáveis numa apresentação.

**A árvore de decisão sem restrições repete exatamente o que vimos na aula.** O MAE no próprio treino é **zero** (ela decorou cada refeição), mas na validação cruzada é o pior de todos (cerca de 2.900), pior até que prever sempre a média. É o *overfitting* em sua forma mais pura.

**Os conjuntos de árvores ganham.** Random Forest, HistGradientBoosting e XGBoost reduzem o erro de 2.360 (baseline) para 1.700–1.850, uma melhora de 22–29%. A Ridge fica perto, o que mostra que boa parte da relação é aproximadamente linear (carboidrato para cima, proteína e fibra para baixo).

**A personalização funciona.** O mesmo HistGradientBoosting erra 2.130 só com os atributos da refeição, 2.010 quando ganha os dados clínicos (HbA1c, HOMA-IR) e 1.820 com a assinatura glicêmica. A assinatura do D1–6 vale mais que os exames de sangue para prever como a pessoa responde a uma refeição, o que confirma no modelo o que a seção 6.3 mostrou nos dados.
"""

T["s81_mlp_resp"] = r"""
A rede neural usa a topologia não sequencial da aula de RNA. O bloco A (pessoa) vai direto para o `concatenate`, o caminho "largo". O bloco B (refeição) passa por duas camadas densas de 64 neurônios, o caminho "profundo". Há uma saída principal (iAUC) e uma **saída auxiliar** (pico incremental) ligada só ao caminho profundo, com `loss_weights` de 0,8 e 0,2. A saída auxiliar obriga as camadas ocultas a representar também a "altura" da curva, que é uma informação relacionada mas não idêntica à área. A imputação e a padronização (`StandardScaler`, como na observação sobre normalização da aula) são ajustadas só no treino, e os alvos também são padronizados. O treino usa `EarlyStopping` (paciência de 20 épocas, restaurando os melhores pesos) e `ModelCheckpoint` (salva em `modelos/mlp_refeicao.keras`). A validação interna do *early stopping* separa 15% dos **participantes** de treino, e não 15% das linhas.

**O que as curvas de aprendizagem mostram?** A perda de treino cai continuamente, enquanto a de validação para de melhorar nas primeiras dezenas de épocas e depois sobe. Esse é o ponto em que a rede começa a decorar as refeições das pessoas de treino. O *early stopping* interrompe o treino nesse ponto e devolve os pesos da melhor época. A saída auxiliar tem curvas muito parecidas com a principal, o que é esperado, já que pico e área são fortemente correlacionados. Na validação cruzada a MLP (MAE de cerca de 1.890) fica no nível da Ridge e um pouco atrás dos conjuntos de árvores. **Com cerca de mil exemplos tabulares, os métodos de árvore costumam vencer redes neurais**, porque lidam bem com escalas e interações sem precisar de muitos dados para aprender a "forma" da função. Esse é um resultado conhecido da literatura de dados tabulares, e não uma falha da rede.
"""

T["s81_teste_resp"] = r"""
Escolhemos o **HistGradientBoosting** como modelo de refeição. Ele é o segundo melhor na validação cruzada, a apenas cerca de 8% da Random Forest e com menor variação entre folds, lida nativamente com valores faltantes e é rápido o bastante para o recomendador, que precisa fazer milhares de previsões por participante. Nos 9 participantes de teste, que o modelo nunca viu, o MAE é cerca de 2.030, contra 2.480 de prever a média. A correlação de postos entre previsto e real é 0,60: o modelo ordena bem quais refeições vão subir mais para cada pessoa, mesmo errando a magnitude exata. No gráfico de barras, o modelo acerta a ordem de grandeza na maioria das refeições sorteadas e tende a "encolher" os extremos (subestima as respostas muito altas), um comportamento típico de modelos de regressão treinados com o erro quadrático.
"""

T["s82"] = r"""
### 8.2 A ponte entre os dois níveis

Para que o modelo do dia "enxergue" as refeições, somamos o iAUC **previsto** de todas as refeições do dia e subtraímos a soma típica da pessoa no histórico. Dois cuidados evitam vazamento de informação. O primeiro: as previsões para participantes de treino são **out-of-fold**, feitas por um modelo de refeição que não viu aquela pessoa. O segundo é mais sutil e foi descoberto durante o trabalho. O modelo de refeição usa a glicose pré-refeição, que é glicose medida **no próprio dia-alvo**. Na primeira versão da ponte isso vazava o alvo para dentro dos atributos: num dia de glicose alta, a glicose pré-refeição alta fazia o modelo prever iAUC *menor* (o coeficiente da glicose pré-refeição é negativo), e a ponte apareceu com correlação negativa com o alvo. A correção é usar, para a ponte e para os planos do recomendador, a glicose pré-refeição **típica** da pessoa para aquele tipo de refeição no D1–6.
"""

T["s82_resp"] = r"""
Depois da correção, a ponte tem correlação positiva com o alvo nas linhas do D9, que é a direção fisiológica correta, e praticamente nula quando juntamos D7, D8 e D9. É um sinal fraco, como todos os sinais de comportamento no nível do dia. A seção 8.5 mostra por quê.
"""

T["s83"] = r"""
### 8.3 Modelo do dia

Agora o alvo é `y_delta` (glicose média do dia − média D1–6), com as 99 linhas de treino (33 participantes × D7, D8, D9), avaliado só no D9. Os atributos se dividem em contexto (56: histórico de CGM, comportamento médio do histórico, assinatura, clínicos) e comportamento (27: desvios do dia e do dia anterior em relação ao histórico, incluindo a ponte). O microbioma é testado à parte.
"""

T["s83_resp"] = r"""
**O que esta tabela responde?** Ela testa três decisões de projeto com o mesmo protocolo de validação.

**O aumento de dados (D7 e D8 como alvos extras) não ajudou.** Para os três modelos, treinar só com as linhas do D9 deu erro igual ou menor. O D7 e o D8 tiveram cardápios diferentes do D9 (o D7 teve, em média, desvio de −3,5 mg/dL, e o D9 de quase zero), então as linhas extras ensinam ao modelo padrões de "outros dias" que não se transferem bem para o D9. Mantemos o aumento no modelo final porque ele estabiliza o treino da rede neural, mas **registramos como resultado negativo que ele não melhora a métrica**.

**O microbioma e os escores Viome não ajudam.** Com 33 pessoas, sete atributos a mais que não têm relação clara com a variação diária só acrescentam ruído. Isso era esperado e é coerente com a literatura: o microbioma tem associação com a resposta glicêmica em estudos com centenas de pessoas, não com dezenas.

**Comportamento e ponte quase não mudam o erro.** A linha "só contexto" fica no mesmo nível (ou melhor) que o modelo completo. **Para prever o D9, quase toda a informação útil está no histórico da pessoa.** Essa observação é tão importante para o recomendador que a seção 8.5 é dedicada a ela.
"""

T["s83_mlp_resp"] = r"""
**MLP funcional no nível do dia.** A arquitetura é a mesma do nível refeição. O `input_A` recebe a pessoa (assinatura + clínicos, 17 atributos) e vai direto para o `concatenate`. O `input_B` recebe o histórico, o comportamento e a ponte (61 atributos) e passa pelas camadas ocultas. A **saída auxiliar** é o tempo no alvo 70–140 do dia, com peso definido pela busca. O `KerasRegressor` usado na aula foi removido das versões novas do Keras, então fizemos a busca aleatória à mão, com as mesmas distribuições do notebook de RNA: número de camadas, número de neurônios, taxa de aprendizado sorteada de uma distribuição `reciprocal` (log-uniforme entre 3·10⁻⁴ e 3·10⁻²), *dropout* e peso da saída auxiliar. Cada configuração foi avaliada com a mesma validação cruzada por participante dos outros modelos.

**O que a busca e as curvas mostram?** As melhores configurações são **pequenas**: 2 camadas de 8 neurônios, sem *dropout*, com peso alto (0,5) na saída auxiliar. Com 99 exemplos, uma rede com milhares de parâmetros decora o treino. A rede vencedora tem cerca de 600 parâmetros treináveis, e mesmo assim a curva de validação se estabiliza cedo, enquanto a de treino continua caindo. O peso alto na saída auxiliar funciona como regularização: obrigar as camadas ocultas a prever também o tempo no alvo impede que elas se especializem em ruído da saída principal. Esse é exatamente o argumento da aula para saídas auxiliares.
"""

T["s84_resp"] = r"""
### 8.4 Comparação dos modelos do dia

**O que podemos concluir deste gráfico?** Na validação cruzada, a MLP funcional, o XGBoost e a Random Forest ficam abaixo do baseline 1, com MAE em torno de 5,7–6,0 mg/dL contra 6,9, uma redução de cerca de 15%. A MLP também é a mais estável entre os folds. A árvore de decisão sozinha e a Ridge com todos os atributos ficam **piores** que o baseline. A árvore por *overfitting*; a Ridge porque, com 83 atributos e 99 linhas, mesmo a regularização não impede que ela distribua peso por atributos ruidosos. É o equilíbrio entre *underfitting* e *overfitting* da aula: o modelo linear simples de 4 atributos (baseline 3) é melhor que o linear com todos. Os ganhos são modestos e as barras de erro se sobrepõem, então **nenhum modelo é claramente superior aos outros**. O que se pode afirmar com segurança é que os conjuntos de árvores e a rede pequena extraem algo do histórico que a média simples não captura.
"""

T["s84_imp_resp"] = r"""
**Quais atributos importam de fato?** A importância por permutação mede quanto o MAE piora quando embaralhamos um atributo, quebrando sua relação com o alvo. Ela foi calculada **fora da amostra**, em cada fold de validação, para mostrar o que generaliza, e não o que o modelo decorou. Os atributos do topo são de contexto: variabilidade do histórico (desvio padrão, CV, MAGE), média ponderada, glicose noturna, pico médio da assinatura. Eles dizem ao modelo **quanto essa pessoa costuma oscilar e para onde tende a voltar**, o que captura a regressão à média discutida na seção 6.7. Atributos de comportamento aparecem pouco e com importância pequena.
"""

T["s86"] = r"""
### 8.5 Prever não é decidir

Um modelo pode prever bem o D9 e mesmo assim ser inútil para recomendar, se a previsão não mudar quando o comportamento muda. Testamos isso diretamente: pegamos as linhas do D9 e alteramos **só** os atributos de comportamento (−50 g de carboidrato, +0,8 MET depois das refeições, −3.000 de iAUC previsto), mantendo o contexto fixo.
"""

T["s86_sens"] = r"""
**O que esta tabela revela?** Os melhores modelos preditivos praticamente **ignoram o comportamento**: cortar 50 g de carboidrato muda a previsão em centésimos de mg/dL. Um recomendador construído sobre eles devolveria qualquer plano, porque todos teriam a mesma previsão. A pergunta é por que o comportamento não aparece, se a seção 4 mostrou efeitos claros de carboidrato, proteína e atividade nas refeições. Para investigar usamos **todos os 9 dias** dos participantes de treino (cerca de 300 participante-dias) e comparamos cada pessoa com ela mesma (efeito fixo de participante, erros agrupados por pessoa).
"""

T["s86_resp"] = r"""
**O que estas três regressões mostram?** Elas são, provavelmente, o resultado metodológico mais importante do trabalho.

**(a) Erro de medida dilui o efeito.** O carboidrato das refeições **padronizadas**, cujos macros são exatos e foram definidos pelo protocolo, tem efeito claro: cerca de 0,07 mg/dL na média do dia por grama, com p < 0,001. O carboidrato **livre**, estimado a partir de fotos, tem efeito cerca de 10 vezes menor e não significativo. É o mesmo nutriente. A diferença é o **viés de atenuação**: quando a variável explicativa é medida com muito ruído, o coeficiente estimado é puxado para zero. Um jantar de "60 g de carboidrato" pode ter sido 30 ou 100. O modelo do dia, treinado principalmente com a variação do jantar e dos lanches (o café e o almoço eram iguais para todos no D7–9), não tinha como aprender o efeito do comportamento.

**(b) O efeito é personalizado.** A interação entre o carboidrato padronizado e o fator de resposta da assinatura é forte e significativa. Para quem responde pouco, cada grama quase não muda a média do dia; para quem responde muito, o efeito é várias vezes maior. A personalização vista no nível refeição se confirma no nível do dia.

**(c) A conversão entre refeição e dia é "mecânica".** O iAUC é uma área em mg/dL·min. Dividido por 1.440 minutos, ele é exatamente a contribuição daquela subida para a média do dia. Se o efeito de uma refeição não durasse mais que 2 h nem gerasse compensação, o coeficiente de ΣiAUC/1440 sobre a média do dia seria 1. O valor estimado com as refeições padronizadas fica próximo de 1, com intervalo de confiança que contém 1.

**A solução: separar previsão de decisão.** O recomendador usa um **modelo de decisão** com duas partes:

$$\widehat{D9}(\text{plano}) = \underbrace{\overline{D1..6}}_{\text{histórico}} + \underbrace{h(\text{contexto})}_{\text{Random Forest}} + \underbrace{K\cdot\frac{\sum \widehat{iAUC}(\text{refeições do plano}) - \sum \widehat{iAUC}_{\text{típico}}}{1440}}_{\text{modelo de refeição personalizado}}, \quad K = 1.$$

A primeira parte, $h$, é uma Random Forest treinada só com o contexto. É ela que dá a precisão preditiva, como mostra a tabela de comparação, e ela não muda com o plano. A segunda parte transforma, pela relação mecânica validada em (c), a resposta personalizada prevista pelo modelo de refeição (que sabe o efeito de carboidrato, fibra, proteína, horário e caminhada para *aquela* pessoa) em mudança da média do dia. A estimativa causal dessa parte vem do único pedaço quase experimental do dataset, o cardápio padronizado atribuído pelo protocolo, e não de comportamentos escolhidos livremente. Isso a torna muito menos sujeita a confusão. Usamos K = 1, o valor teórico, que está dentro do intervalo estimado, em vez do ponto estimado, que é ruidoso.
"""

T["s85_resp"] = r"""
### 8.6 Avaliação final no conjunto de teste

**O que podemos concluir?** Esta é a parte do trabalho em que mais precisamos ser honestos. **Nos 9 participantes de teste, nenhum modelo vence o baseline "D9 = média D1–6" no D9.** Os modelos que eram cerca de 15% melhores na validação cruzada ficam alguns mg/dL piores no teste. Três fatores explicam isso. O primeiro é o tamanho: com 9 pessoas, o MAE do teste é a média de 9 números, e uma única pessoa com um D9 atípico muda o resultado em mais de 1 mg/dL. Na validação cruzada a variação entre folds de ~7 pessoas foi de 1 a 2 mg/dL, da mesma ordem que a diferença entre modelos. O segundo é que o teste tem uma variância do D9 maior que a do treino, ou seja, é um conjunto "difícil". O terceiro é a regressão à média: a principal pista que os modelos aprenderam ("quem oscila muito tende a cair abaixo da média num dia qualquer") ajuda em média, mas erra feio para quem, naquele D9, oscilou para cima. Quando olhamos os 27 dias de teste (D7–D9), a diferença entre modelos e baseline é menor.

A conclusão defensável é a seguinte: **com 42 participantes, não temos evidência de que algum modelo preveja a glicose média do D9 melhor que a média do histórico da própria pessoa**. A pequena vantagem na validação cruzada não se confirmou num teste independente. Esse resultado negativo é importante. Ele mostra que o histórico de seis dias já é um preditor excelente (r = 0,93), que o espaço para melhorar a *previsão* é pequeno e que a contribuição útil do trabalho está menos em prever o D9 e mais em **entender como cada pessoa responde à comida** (modelo de refeição, assinatura) e em usar isso para **decidir**, que é o papel do recomendador a seguir.
"""
