# Características: idade, pressão_sistólica, frequência_cardíaca, temperatura
# Classes: emergência, urgente, normal
if __package__:
    from .ID3 import ID3
    from .dicisionTree import ArvoreDecisao
    from .ID3 import visualizar_arvore
else:
    from ID3 import ID3
    from dicisionTree import ArvoreDecisao
    from ID3 import visualizar_arvore
from pathlib import Path


regras_triagem = [
"SE pressão_sistólica > 180 OU pressão_sistólica < 90 ENTÃO emergência",
"SE frequência_cardíaca > 120 E idade > 65 ENTÃO urgente",
"SE temperatura > 39 ENTÃO urgente",
"SENÃO normal"
]

# ID3 trabalha com categorias, então os valores numéricos são agrupados
# conforme os limites das regras acima.
exemplos_triagem = [
    {
        "pressão_sistólica": "acima de 180",
        "frequência_cardíaca": "120 ou menos",
        "idade": "65 ou menos",
        "temperatura": "39 ou menos",
        "classe": "emergência",
    },
    {
        "pressão_sistólica": "abaixo de 90",
        "frequência_cardíaca": "120 ou menos",
        "idade": "65 ou menos",
        "temperatura": "39 ou menos",
        "classe": "emergência",
    },
    {
        "pressão_sistólica": "90 a 180",
        "frequência_cardíaca": "acima de 120",
        "idade": "acima de 65",
        "temperatura": "39 ou menos",
        "classe": "urgente",
    },
    {
        "pressão_sistólica": "90 a 180",
        "frequência_cardíaca": "acima de 120",
        "idade": "65 ou menos",
        "temperatura": "39 ou menos",
        "classe": "normal",
    },
    {
        "pressão_sistólica": "90 a 180",
        "frequência_cardíaca": "120 ou menos",
        "idade": "acima de 65",
        "temperatura": "39 ou menos",
        "classe": "normal",
    },
    {
        "pressão_sistólica": "90 a 180",
        "frequência_cardíaca": "120 ou menos",
        "idade": "65 ou menos",
        "temperatura": "acima de 39",
        "classe": "urgente",
    },
    {
        "pressão_sistólica": "90 a 180",
        "frequência_cardíaca": "120 ou menos",
        "idade": "65 ou menos",
        "temperatura": "39 ou menos",
        "classe": "normal",
    },
]
caracteristicas_triagem = [
    "pressão_sistólica",
    "frequência_cardíaca",
    "idade",
    "temperatura",
]
arvore_triagem = ID3(
    exemplos_triagem,
    caracteristicas_triagem,
    "classe",
    min_samples=1,
)


def imprimir_arvore(no, recuo=""):
    if "classe" in no:
        print(f"{recuo}-> {no['classe']}")
        return

    print(f"{recuo}{no['caracteristica']}")
    for valor, filho in no["ramos"].items():
        print(f"{recuo}  [{valor}]")
        imprimir_arvore(filho, recuo + "    ")


print("Árvore de decisão de triagem (ID3):")
imprimir_arvore(arvore_triagem)

# Gera uma imagem da árvore de triagem com Graphviz.
visualizar_arvore(
    arvore_triagem,
    nome_arquivo=str(Path(__file__).with_name("arvore_triagem")),
    formato="png",
)

# Variáveis: renda, idade, score_credito, divida_atual, historico_pagamentos
# Árvore resultante:
"""
SE score_credito >= 700:
SE renda >= 5000:
APROVADO (confiança: 95%)
SENÃO:
SE divida_atual < 30% da renda:
APROVADO (confiança: 78%)
SENÃO:
NEGADO
SENÃO:
SE historico_pagamentos == "excelente" E renda >= 8000:
APROVADO (confiança: 65%)
SENÃO:
NEGADO
"""

# Segmentação baseada em comportamento de compra
segmentos = {
"VIP": "compras_mensais > 5 E valor_medio_pedido > 200",
"Frequente": "compras_mensais > 2 E tempo_cliente > 12",
"Ocasional": "compras_mensais <= 2 E valor_total > 500",
"Em_risco": "dias_ultima_compra > 90 E valor_total > 1000",
"Novo": "tempo_cliente <= 3"
}

class DetectorFraudeArvore:
    def __init__(self):
        self.arvore = ArvoreDecisao(
        criterio='gini',
        max_profundidade=8,
        min_amostras_folha=50, # Evitar overfitting em classe minoritária
        class_weight='balanced' # Balancear classes
        )
    def features_fraude(self, transacao):
        return [
            transacao['valor'],
            transacao['horario'],
            transacao['localizacao_diferente'],
            transacao['frequencia_diaria'],
            transacao['tipo_estabelecimento']
        ]

# Parâmetros: temperatura, pressão, vibração, velocidade
# Classes: aprovado, defeito_menor, defeito_maior, rejeitar
arvore_qualidade = ArvoreDecisao(
criterio='entropia',
max_profundidade=6
)
# Regras típicas extraídas:
"""
SE temperatura > 85°C:
REJEITAR (risco superaquecimento)
SENÃO SE vibração > 0.5mm:
SE velocidade > 1000rpm:
DEFEITO_MAIOR
SENÃO:
DEFEITO_MENOR
SENÃO:
APROVADO
"""