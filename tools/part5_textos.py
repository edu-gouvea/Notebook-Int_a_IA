T["s9"] = r"""
## 9. O sistema de recomendação

> **Aviso.** Este é um sistema acadêmico, feito para uma disciplina de Inteligência Artificial com dados de 45 pessoas. Ele **não substitui orientação médica ou nutricional**, não considera medicamentos (como metformina ou insulina, que não estão no dataset), não avalia efeitos de longo prazo (por exemplo, de mais gordura saturada) e não deve ser usado para decisões reais de saúde.

### 9.1 Como o sistema funciona

Para cada participante, o sistema recebe apenas o D1–6 e devolve um plano para o D7–D9. As peças são as seguintes.

**Cenário de referência ("tudo como antes").** É o comportamento médio da própria pessoa no D1–6. A previsão de referência para o D9 é a média do histórico mais a parte de contexto $h$.

**Espaço de ações realistas.** Em vez de inventar dietas, o sistema monta os planos a partir do **cardápio pessoal**. Para o **café** e o **almoço**, ele oferece as refeições padronizadas do protocolo (5 cafés e 9 almoços), que a pessoa comeu de fato no histórico e para as quais sabemos como ela responde. Para o **jantar**, ele oferece os jantares que a própria pessoa fez no D1–6, cada um em três versões: original, com 30% do carboidrato trocado por proteína (mesmas calorias) e com uma porção de salada ou legumes (+6 g de fibra). Se a pessoa costuma jantar depois das 19h30, há também a opção de jantar às 19h. Para o **lanche**, ele oferece os lanches da própria pessoa ou nenhum lanche. Para a **atividade**, há uma caminhada leve de 30 minutos logo após o café, o almoço ou o jantar, ou nenhuma. A intensidade é o percentil 90 dos METs pós-refeição **que a própria pessoa já atingiu** no histórico.

**Restrições de segurança.** As calorias do dia ficam entre 85% e 115% da média da pessoa, a proteína do dia fica em pelo menos 90% da média dela, café, almoço e jantar nunca são pulados e a atividade nunca passa do que a pessoa já fez. Planos que violam as restrições recebem uma penalidade grande no objetivo.

**Previsão.** Usamos o modelo de decisão da seção 8.5. Para cada refeição do plano, o modelo de refeição (que **não viu** esta pessoa no treino) prevê o iAUC, usando a assinatura dela, o horário, os macros e o nível de atividade depois de comer. A soma do dia, comparada com a soma típica do histórico, vira mudança da glicose média.

**Penalidade de distância.** Um otimizador sempre "explora" o modelo: ele procura as regiões onde a previsão é boa, inclusive onde o modelo nunca viu dados e pode estar errado. Para evitar isso, o objetivo soma uma penalidade proporcional à distância padronizada entre o plano e o comportamento habitual da pessoa (carboidrato, calorias, proteína, gordura, fibra, horário do jantar, atividade e número de refeições). O sistema prefere mudanças pequenas e plausíveis a revoluções na dieta.
"""

T["s9_busca"] = r"""
### 9.2 A busca: algoritmo genético

O espaço de planos é grande: com cerca de 5 cafés, 9 almoços, até 36 variantes de jantar, alguns lanches e 4 opções de caminhada, cada dia tem dezenas de milhares de combinações, e três dias passam de 10¹³. Uma busca em grade é inviável. Usamos um **algoritmo genético**, um dos métodos de busca clássicos da disciplina de IA. Cada indivíduo é um plano, codificado como uma matriz 3 × 5 (dias × [café, almoço, jantar, lanche, caminhada]). A população tem 80 planos e evolui por 40 gerações com **seleção por torneio** (o melhor entre 3 sorteados), **cruzamento uniforme** (cada gene vem de um dos pais com probabilidade 1/2), **mutação** (cada gene é sorteado de novo com probabilidade 0,15) e **elitismo** (os 4 melhores passam intactos). O objetivo a minimizar é

$$J = \widehat{\Delta}_{D9} + 0{,}25\,(\widehat{\Delta}_{D7} + \widehat{\Delta}_{D8}) + \lambda \cdot \text{distância} + 50 \cdot \text{violações}.$$

O D9 tem peso maior porque é o alvo do enunciado. O D7 e o D8 entram com peso menor para que os planos desses dias também sejam sensatos, e não arbitrários.

Para comparação, o gráfico mostra também uma busca aleatória com o mesmo número de avaliações (3.200).

Uma checagem de coerência é feita antes de usar o sistema. Por eficiência, os atributos dos planos são calculados de forma vetorizada (milhares de planos de uma vez). A célula seguinte confirma que essa versão vetorizada produz **exatamente** os mesmos números que a função `utils.comportamento_dia` usada nos dados reais.
"""

T["s9_ga_resp"] = "### PLACEHOLDER s9_ga_resp"

T["s9_demo"] = r"""
### 9.3 A função `recomendar(participant_id)` e a demonstração

A função `recomendar` junta tudo. Ela monta o cardápio pessoal, roda o algoritmo genético, calcula a previsão de referência e a do plano e gera uma tabela dia a dia. Também gera uma **frase de explicação**, obtida por ablação: cada decisão do D9 é trocada pela opção "de costume" (o café e o almoço que o protocolo serviria, o jantar mais típico da pessoa, o lanche habitual, nenhuma caminhada) e medimos quanto a previsão piora. As decisões que mais pioram a previsão ao serem desfeitas são as que mais contribuem para o resultado. A função usa sempre modelos que não viram a pessoa, o que a torna adequada para a demonstração ao vivo.

Demonstramos com três participantes do **conjunto de teste**, um de cada grupo clínico.
"""

T["s9_demo_resp"] = "### PLACEHOLDER s9_demo_resp"

T["s10"] = r"""
## 10. Avaliação do recomendador

Não temos como aplicar o plano em ninguém, então a avaliação é necessariamente indireta. Geramos o plano de cada um dos 42 participantes, sempre com modelos que não viram aquela pessoa (fora da amostra para os de treino e modelo final para os de teste), e fazemos três perguntas: os planos são coerentes com o conhecimento estabelecido? Os ganhos previstos fazem sentido entre os grupos? Quem, por acaso, se comportou de forma parecida com o plano teve um D9 melhor que o previsto?
"""

T["s10_retro_resp"] = "### PLACEHOLDER s10_retro_resp"
T["s10_lit_resp"] = "### PLACEHOLDER s10_lit_resp"
T["s10_grupo_resp"] = "### PLACEHOLDER s10_grupo_resp"

T["s10_causal"] = r"""
### 10.4 Correlação não é causa

Todo o sistema se apoia na ideia de que mudar o comportamento muda a glicose na direção que o modelo aprendeu. Num estudo observacional isso é uma hipótese, não um fato, e há quatro ameaças concretas.

**Confusão.** Pessoas que caminham depois de comer podem ser diferentes de outras formas (mais jovens, mais ativas em geral, mais preocupadas com a saúde). Reduzimos esse viés comparando cada pessoa com ela mesma (efeitos fixos, assinatura individual), mas não eliminamos o que varia *dentro* da pessoa de um dia para outro: um dia em que ela caminha mais pode ser também um dia com menos estresse ou melhor sono.

**Causalidade reversa.** A seção 4.7 mostrou que, entre pessoas, quem come mais carboidrato tem glicose *menor*, porque quem tem diabetes come menos. Um modelo ingênuo teria recomendado mais carboidrato. Expressar o comportamento em relação ao histórico da própria pessoa foi a defesa contra isso.

**Erro de medida.** O carboidrato estimado por foto é tão ruidoso que seu efeito some nos dados (seção 8.5). Usamos o cardápio padronizado, a única parte do dataset com macros exatos e atribuídos pelo protocolo, como fonte do efeito causal. É o mais próximo de um experimento que temos, mas o cardápio não foi sorteado: todos comeram o mesmo café no mesmo dia, então o efeito do café se mistura um pouco com o efeito do dia.

**Tamanho e extrapolação.** São 42 pessoas, e o modelo de refeição foi treinado com refeições que essas pessoas escolheram. Combinações muito diferentes das observadas são extrapolação, e por isso existe a penalidade de distância.

**O que seria preciso para validar de verdade.** Um **ensaio clínico randomizado e cruzado** (*crossover*): cada participante passaria alguns dias seguindo o plano personalizado e alguns dias seguindo uma orientação genérica (ou o comportamento habitual), em ordem sorteada, com CGM e refeições com macros controlados. A comparação dentro da pessoa, com a ordem sorteada, eliminaria a confusão e a causalidade reversa. O próprio CGMacros mostra que o desenho é viável: o cardápio padronizado já é meio caminho andado.
"""

T["s11"] = "### PLACEHOLDER s11"
