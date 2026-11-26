T["intro"] = r"""
## 4. Análise exploratória

Antes de modelar, queremos entender o fenômeno: como a glicose responde ao que a pessoa come e faz, quanto essa resposta varia entre pessoas e quanto do D9 já está "escrito" no histórico. Cada gráfico vem acompanhado de uma pergunta de reflexão, como nos notebooks da aula, e a resposta vem logo abaixo.

Começamos por um achado que não está no enunciado e que muda a forma de pensar o problema. Ao procurar refeições duplicadas, percebemos que muitas refeições têm **exatamente os mesmos macros em pessoas diferentes**, o que não aconteceria por acaso com comida fotografada em vida livre.
"""

T["cardapio"] = r"""
**O que esta tabela revela?** Todos os cafés da manhã e 98% dos almoços do CGMacros são **refeições padronizadas pelo protocolo do estudo**. Os participantes receberam um cardápio fixo, e esse cardápio é **o mesmo para todos no mesmo dia**: no D1 todo mundo tomou o café de 448 kcal (66 g de carboidrato, 22 g de proteína, 10,5 g de gordura) e almoçou a refeição de 830 kcal, e assim por diante. Apenas o **jantar e os lanches são de vida livre**. O cardápio também tem repetições planejadas: o café do D1 volta no D6, o do D2 no D7, o do D3 no D8 e o do D5 no D9. E os cafés dos dias 1, 2 e 3 têm **os mesmos 66 g de carboidrato**, mudando só a proteína (22 → 66 g) ou a gordura (10,5 → 42 g).

Isso tem três consequências para o trabalho. A primeira é boa: dentro de um estudo observacional existe um **pequeno experimento controlado**. Todos comeram as mesmas refeições, então podemos comparar pessoas diferentes diante do mesmo estímulo e a mesma pessoa diante de composições diferentes, sem o viés de "cada um escolhe o que come". A segunda exige cuidado: no D7–D9 o café e o almoço observados foram iguais para todo mundo, então, *no nível do dia*, só o jantar, os lanches e a atividade física variam entre as pessoas, e o modelo do dia não consegue aprender o efeito do café e do almoço por essa via. A terceira é que o efeito do café e do almoço terá de ser aprendido no **nível da refeição**, o que reforça a arquitetura de dois níveis proposta na formulação. Também ganhamos um "cardápio" realista para o recomendador: são refeições que todos já comeram e para as quais conhecemos a resposta individual de cada pessoa.
"""

T["s41"] = r"""
### 4.1 Perfil glicêmico ao longo do dia, por grupo clínico
"""

T["s41_resp"] = r"""
**O que podemos concluir deste gráfico?** Os três grupos estão separados o dia inteiro, e a separação aumenta justamente nos momentos de refeição. O grupo saudável fica quase o tempo todo dentro da faixa de 70–140 mg/dL, com curvas suaves. O grupo de DM2 vive acima de 150 mg/dL e tem um pico enorme, de mais de 200 mg/dL, entre 8h e 11h, depois do café da manhã. O grupo de pré-diabetes fica no meio e mostra o mesmo pico matinal em versão menor. O pico da manhã é bem mais pronunciado que o do almoço ou o do jantar. Isso combina com o fenômeno do alvorecer, a subida de hormônios contrarreguladores de madrugada que deixa a pessoa mais resistente à insulina no início do dia. Também combina com o fato de o café padronizado ser consumido pouco depois do jejum noturno. No DM2 também se vê uma subida lenta e contínua à noite (das 18h à meia-noite), coerente com jantares de vida livre e pouca atividade.
"""

T["s42"] = r"""
### 4.2 A curva pós-prandial: o coração do problema

Para cada refeição extraímos a glicose de 30 minutos antes até 180 minutos depois e subtraímos a linha de base, que é a média de −15 a 0 min. Disso derivamos três medidas. O **iAUC de 2 h** é a área positiva acima da linha de base entre 0 e 120 min, em mg/dL·min. O **pico incremental** é o maior valor acima da linha de base. O **tempo até o pico** é o minuto em que esse pico acontece. A função é `utils.postprandial`. Uma refeição é considerada **válida** se tem linha de base e pelo menos 80% das leituras de 0 a 120 min. Ela é **isolada** se nenhuma outra refeição aconteceu entre 60 minutos antes e 120 minutos depois, porque, caso contrário, a curva mistura duas refeições. Para as curvas médias usamos só refeições válidas e isoladas.
"""

T["s42_resp"] = r"""
**O que podemos concluir destes gráficos?** Por grupo clínico, as três curvas começam a subir juntas por volta de 15 min, mas o DM2 sobe mais (cerca de 45 mg/dL contra 26 no saudável), demora mais para atingir o pico (75 min contra 45 min) e **não volta à linha de base em 3 horas**. Essa demora em voltar é a assinatura da resistência à insulina. Por tipo de refeição, o café da manhã produz o pico mais alto e mais rápido (cerca de 50 mg/dL aos 50 min), o jantar e o almoço produzem curvas mais baixas e prolongadas, e o lanche é a menor resposta. Por faixa de carboidrato, a resposta cresce claramente de ≤20 g para 50–80 g. A faixa acima de 80 g não sobe mais que a de 50–80 g, mas demora mais para cair. Isso provavelmente acontece porque refeições muito grandes costumam vir acompanhadas de muita gordura e proteína, que retardam a absorção, como veremos a seguir.
"""

T["s42b_resp"] = r"""
**E dentro de cada grupo?** A diferença entre café e jantar quase não existe nos saudáveis, cresce no pré-diabetes e é dramática no DM2. Nesse grupo, o café causa um pico médio de cerca de 80 mg/dL, quase o dobro do jantar. Ou seja, **a hora do dia importa muito mais para quem já tem o metabolismo comprometido**, e é aí que um recomendador tem mais espaço para ajudar.
"""

T["s43"] = r"""
### 4.3 Carboidrato, fibra, proteína e gordura
"""

T["s43_resp"] = r"""
**O que podemos concluir destes gráficos?** O carboidrato é o macronutriente mais associado à resposta glicêmica (Spearman de 0,32 com o iAUC), mas a nuvem é muito espalhada. Para a mesma quantidade de carboidrato, o iAUC varia de zero a mais de 10.000. As retas por grupo mostram que o DM2 sobe mais por grama de carboidrato que os outros dois grupos. A fibra tem correlação negativa (−0,17), como esperado. A proteína e a gordura quase não aparecem nesta correlação simples. Isso não quer dizer que elas não importem: refeições com mais proteína e gordura também costumam ter mais carboidrato, e uma correlação simples mistura esses efeitos. Para separá-los precisamos de comparações em que o carboidrato fique fixo, e o protocolo do estudo nos dá exatamente isso.
"""

T["s43b_resp"] = r"""
**Proteína e gordura achatam a curva para o mesmo carboidrato?** Sim, e de forma clara. Os três cafés têm 66 g de carboidrato e foram comidos pelas mesmas 43 pessoas. Quando a proteína sobe de 22 para 66 g, o iAUC mediano cai de cerca de 5.200 para 3.200, uma queda de mais de um terço, e 88% das pessoas responderam menos (teste de Wilcoxon pareado com p < 0,001). Quando é a gordura que sobe, de 10,5 para 42 g, o efeito é menor mas ainda significativo: 70% das pessoas responderam menos (p = 0,01). Como cada pessoa é comparada com ela mesma, diferenças de metabolismo entre pessoas não explicam o resultado. Ele é coerente com a fisiologia: proteína e gordura retardam o esvaziamento do estômago e a proteína estimula a secreção de insulina. Para o recomendador, isso justifica uma ação do tipo "acrescentar proteína à refeição mais rica em carboidrato".

Uma ressalva honesta: os três cafés foram comidos em dias diferentes (D1/D6, D2 e D3), então parte da diferença poderia vir do dia, por exemplo da adaptação ao sensor. O café base foi comido duas vezes, no D1 e no D6, e na média por pessoa usamos as duas ocasiões, o que atenua esse problema.
"""

T["s43c_resp"] = r"""
Para combinar todos os fatores numa única análise, ajustamos uma regressão linear do iAUC com **efeito fixo de participante**: cada pessoa ganha seu próprio intercepto. Com isso, os coeficientes medem o efeito *dentro da pessoa* (a mesma pessoa, comendo mais carboidrato, sobe quanto a mais?) e não diferenças entre pessoas. Os resultados se resumem assim:

- **Carboidrato:** cerca de +34 mg/dL·min por grama.
- **Fibra:** cerca de −117 por grama. Cada grama de fibra "cancela" mais ou menos 3,5 g de carboidrato.
- **Proteína:** cerca de −16 por grama.
- **Gordura:** coeficiente negativo, mas não significativo quando todos os fatores entram juntos.
- **METs nos 60 min após a refeição:** cerca de −670 por MET.
- **Glicose pré-refeição:** coeficiente negativo, porque quem já começa alto tende a subir menos em termos *incrementais* (regressão à média e saturação).
- **Período do dia:** refeições da tarde e da noite produzem cerca de 1.400 a menos que as da manhã, mesmo com os macros controlados.

O R² de 0,49 diz que metade da variação do iAUC é explicada por esses fatores mais a identidade da pessoa. A outra metade é ruído do sensor, erro na estimativa dos macros e fatores que não medimos (sono, estresse, tipo de carboidrato).
"""

T["s44"] = r"""
### 4.4 Efeito do horário: o mesmo carboidrato sobe mais no jantar ou no café?

O enunciado sugeria a hipótese de que o jantar seria pior. Comparamos refeições com quantidade parecida de carboidrato (40 a 100 g), normalizando o iAUC por grama.
"""

T["s44_resp"] = r"""
**O que podemos concluir?** Nestes dados, **é o contrário: o carboidrato da manhã sobe mais que o da noite**, principalmente no DM2, em que a resposta por grama de manhã tem mediana de cerca de 100, contra uns 55 à noite. No gráfico da direita, cada ponto é uma pessoa, e 32 das 43 estão abaixo da diagonal (manhã pior que noite). No grupo saudável quase não há diferença. Isso contradiz a hipótese do enunciado e é coerente com o fenômeno do alvorecer e com a literatura de "segunda refeição": o café é a primeira refeição após o jejum noturno, quando a sensibilidade à insulina está mais baixa.

Há porém um fator de confusão importante, que precisamos assumir. De manhã, todos comeram cafés padronizados, que são em boa parte alimentos de absorção rápida. À noite, cada um comeu o próprio jantar, que tende a ser uma refeição mista. Parte do "efeito manhã" pode ser um "efeito do tipo de comida". Para o recomendador, a conclusão prática continua válida: **para quem tem resposta matinal forte, deslocar carboidrato do café para mais tarde é uma ação promissora**. É o oposto do "jantar mais cedo e mais leve" que esperávamos, e o sistema deve decidir isso pessoa a pessoa.
"""

T["s45"] = r"""
### 4.5 Atividade física depois de comer

A pergunta é se mexer-se na hora seguinte à refeição reduz o pico. Para não confundir com o tamanho da refeição nem com a pessoa, primeiro retiramos do pico o efeito dos macros e do participante, com uma regressão de efeito fixo, e depois comparamos o **resíduo** entre quartis de METs médios nos 60 minutos após comer.
"""

T["s45_resp"] = r"""
**O que podemos concluir deste gráfico?** Existe um gradiente claro. Quem fica parado depois de comer (cerca de 1,2 MET) tem pico em torno de 3 mg/dL acima do esperado, e quem se mexe (cerca de 2,9 METs, o equivalente a uma caminhada leve) fica cerca de 10 mg/dL abaixo, uma diferença de uns 13 mg/dL entre os extremos. As curvas médias da direita mostram o mesmo: o grupo ativo sobe menos e desce mais rápido. Isso concorda com a literatura sobre caminhada pós-prandial, em que os músculos em atividade captam glicose de forma em grande parte independente da insulina. Também é a ação mais "barata" que o recomendador pode sugerir, porque não exige mudar a comida.

Mas cuidado com a causalidade: as pessoas que caminham depois de comer podem ser diferentes de outras formas. Parte desse viés foi removida ao comparar cada pessoa com ela mesma, mas não todo, porque um dia em que a pessoa caminha mais pode ser também um dia com outras diferenças.
"""

T["s46"] = r"""
### 4.6 Pessoas diferentes respondem de forma diferente à mesma comida

Este é o argumento central para um sistema **personalizado**. Para cada participante ajustamos uma reta iAUC × carboidrato e olhamos a inclinação, ou seja, quanto a glicose sobe por grama de carboidrato.
"""

T["s46_resp"] = r"""
**O que podemos concluir destes gráficos?** A sensibilidade ao carboidrato varia **cerca de 11 vezes** entre as pessoas, e os grupos clínicos se misturam. Há participantes de DM2 com inclinação baixa e pelo menos um saudável (o participante 2) com a inclinação mais alta de todas. O gráfico da direita é ainda mais convincente, porque não depende de reta nenhuma. É **exatamente o mesmo almoço** (94 g de carboidrato, 555 kcal), comido no mesmo dia do protocolo por mais de 40 pessoas, e o iAUC vai de praticamente zero a mais de 10.000. Saber o grupo clínico de alguém ajuda pouco a prever como essa pessoa vai responder a uma refeição específica, um resultado que ecoa os estudos de "nutrição personalizada" da literatura (por exemplo, Zeevi et al., 2015). **Recomendações iguais para todos seriam pouco eficazes**, e o recomendador precisa de atributos que descrevam a resposta individual, calculados a partir do D1–6 de cada pessoa.

Mas essa resposta individual é estável ou é só ruído? O protocolo nos deixa testar isso, porque quatro cafés foram repetidos com 5 dias de intervalo.
"""

T["s46b_resp"] = r"""
**A resposta individual se repete?** Sim. A correlação de postos entre a primeira e a segunda vez que a pessoa comeu o mesmo café fica entre 0,60 e 0,73 nos quatro pares. Quem respondeu muito na primeira vez tende a responder muito de novo, mesmo cinco dias depois. Isso valida a ideia de uma **assinatura glicêmica pessoal** aprendida no D1–6. O par **D2→D7** e o par **D3→D8** são especialmente valiosos: o café do D7 e o do D8, que estão dentro do horizonte de recomendação, já tinham sido comidos no histórico, e a resposta do histórico prevê bem a do futuro. Por outro lado, a correlação não é 1, porque a mesma refeição na mesma pessoa varia de um dia para outro. Esse ruído impõe um limite à precisão de qualquer modelo.
"""

T["s47"] = r"""
### 4.7 Do nível refeição para o nível dia

O alvo do enunciado é a glicose do D9 inteiro, não de uma refeição. A pergunta agora é se, num dia em que a pessoa come mais carboidrato ou se mexe mais, a glicose média do dia muda. Calculamos a correlação de duas formas. **Dentro da pessoa**, subtraindo a média de cada participante, a pergunta é: nos dias em que *esta* pessoa comeu mais, a glicose dela foi maior? **Entre pessoas**, usando a média de cada participante, a pergunta é: quem come mais tem glicose maior?
"""

T["s47_resp"] = r"""
**O que podemos concluir desta tabela?** As duas colunas contam histórias opostas, e entender isso é um dos pontos mais importantes do trabalho. **Entre pessoas**, quem come mais carboidrato tem glicose média **menor** (r ≈ −0,37). Não é que carboidrato faça bem: quem já tem diabetes come menos carboidrato, provavelmente porque foi orientado a isso. É um caso clássico de **confusão por causalidade reversa**. Um modelo treinado ingenuamente com uma linha por pessoa poderia "aprender" que comer mais carboidrato baixa a glicose e recomendar exatamente o contrário do correto. **Dentro da pessoa**, a relação tem o sinal esperado, embora fraca. Nos dias com mais carboidrato a glicose é um pouco maior (r = 0,13), e nos dias com mais atividade física ela é menor (r = −0,25). A atividade é o fator de comportamento com maior associação dia a dia. O efeito do dia anterior ("ontem") é pequeno, exceto o carboidrato do jantar de ontem (r = 0,15), coerente com o jantar elevar a glicose da madrugada seguinte.

O cardápio padronizado permite um teste mais limpo do efeito da comida no nível do dia, porque nele o carboidrato do café e do almoço muda de um dia para outro **igual para todos**, sem que ninguém tenha escolhido.
"""

T["s48"] = r"""
**O que podemos concluir deste gráfico?** Nos dias em que o protocolo serviu mais carboidrato no café e no almoço, a glicose média de todo mundo ficou acima do normal da pessoa, e nos dias com menos carboidrato ficou abaixo. A correlação entre os 9 dias é de cerca de 0,85, com inclinação de aproximadamente **0,08 mg/dL na média do dia por grama de carboidrato**. Esse número é importante porque define a escala do que um recomendador pode conseguir. Reduzir 50 g de carboidrato num dia baixa a média diária em uns 4 mg/dL, em média, e mais em quem é sensível. É um efeito real, mas modesto. Com 9 pontos, a evidência é limitada, e o dia também carrega outras diferenças (por exemplo, o D3 e o D6 tiveram também os jantares de vida livre daquele dia). Ainda assim, é o resultado mais próximo de um experimento que o dataset oferece.

### 4.8 Quão previsível é o D9 a partir do D1–6?

Esta análise define a régua que nossos modelos precisarão vencer.
"""

T["s48_resp"] = r"""
**O que podemos concluir?** O D9 é **muito previsível** a partir do histórico: a correlação entre a glicose média do D1–6 e a do D9 é de 0,93. O baseline ingênuo "D9 = média do D1–6 da própria pessoa" erra, em média, só 7,6 mg/dL. Usar apenas o D6 é pior (8,9), porque um único dia é mais ruidoso que seis. Ignorar quem é a pessoa e prever a média geral erra 22,6. O gráfico da direita mostra que, em torno da média de cada pessoa, a glicose diária oscila em geral menos de ±20 mg/dL, sem tendência de piora ou melhora ao longo dos 9 dias. Também não há sinais de degradação do sensor no fim do período.

Isso tem duas implicações para a modelagem. Primeiro, **o baseline é duro de bater**. Um modelo complexo com 42 participantes dificilmente vai reduzir muito um erro de 7,6 mg/dL, e qualquer ganho precisa ser medido com validação cruzada honesta, por participante. Segundo, o que o comportamento do D7–9 pode mudar é justamente esse desvio de ±10–20 mg/dL em torno do "normal" de cada pessoa. Por isso propomos que o alvo do modelo do dia seja o **desvio do D9 em relação à média D1–6 da própria pessoa** (D9 − média D1–6), e não o valor absoluto. Isso tira do modelo a tarefa fácil (saber que diabéticos têm glicose alta) e o força a aprender a parte difícil e útil (o que, no comportamento, empurra o dia para cima ou para baixo). O valor absoluto previsto é depois reconstruído somando a média do histórico.
"""

T["sintese"] = r"""
### 4.9 Síntese da exploração e implicações para a modelagem

A exploração deixou seis lições, e cada uma muda alguma decisão das próximas etapas.

A primeira é que **o CGMacros é parcialmente experimental**. Café e almoço vieram de um cardápio fixo, igual para todos no mesmo dia, e só jantar, lanches e atividade são de vida livre. No D7–D9 observados, portanto, as pessoas só diferem no jantar, nos lanches e na atividade. O efeito de trocar o café ou o almoço só pode ser aprendido no nível da refeição, onde cada pessoa provou nove almoços e cinco cafés diferentes.

A segunda é que **a resposta à comida é fortemente individual** (cerca de 11 vezes de variação na sensibilidade ao carboidrato, e o mesmo almoço gera de zero a mais de 10.000 de iAUC) **e reprodutível** (ρ ≈ 0,6–0,7 para o mesmo café repetido). Isso justifica construir uma assinatura glicêmica pessoal com o D1–6 e usá-la como atributo.

A terceira é que **os efeitos dos macros têm a direção esperada quando o carboidrato é fixado**. A proteína reduz o iAUC de um café com 66 g de carboidrato em mais de um terço, a fibra reduz, e a atividade física após comer reduz o pico. Essas são as alavancas do recomendador.

A quarta é que **o horário vai contra a hipótese inicial**. O carboidrato da manhã sobe mais que o da noite, principalmente no DM2. O recomendador deve ser capaz de sugerir mover carboidrato para mais tarde, e não o contrário, pessoa a pessoa.

A quinta é que **comparações entre pessoas são confundidas** (quem come mais carboidrato tem glicose *menor*, por causalidade reversa). Todo atributo de comportamento precisa ser expresso em relação ao próprio histórico da pessoa (por exemplo, "carboidrato do D9 menos a média do D1–6"), e a validação precisa separar participantes.

A sexta é que **o D9 é muito previsível pelo histórico** (MAE de 7,6 mg/dL no baseline), e o efeito plausível do comportamento é de alguns mg/dL. Propomos como alvo principal o desvio do D9 em relação à média D1–6 da pessoa, e como métrica central de sucesso **bater o baseline de 7,6 mg/dL em validação cruzada por participante**.

Com isso, a formulação da Etapa 3 fica assim: um **modelo de nível refeição** (cerca de 1.500 refeições, onde redes neurais têm dados suficientes) que prevê o iAUC a partir dos macros, do horário, da glicose pré-refeição, da atividade pós-refeição e da assinatura pessoal; e um **modelo do dia** (42 participantes) que prevê o desvio do D9 a partir do histórico, do comportamento do D7–9 e da soma das respostas previstas pelo modelo de refeição. O recomendador escolhe, dentro do cardápio padronizado e das refeições de vida livre que a própria pessoa já comeu, a combinação que minimiza essa previsão.
"""
