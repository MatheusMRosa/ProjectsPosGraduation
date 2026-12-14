# Características: idade, pressão_sistólica, frequência_cardíaca, temperatura
# Classes: emergência, urgente, normal
if __package__:
    from .ID3 import ID3
    from .CART import CART, visualizar_arvore
    from C45 import C45
    from .dicisionTree import ArvoreDecisao
else:
    from ID3 import ID3
    from CART import CART, visualizar_arvore
    from C45 import C45
    from dicisionTree import ArvoreDecisao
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
    if "ramos" in no:
        for valor, filho in no["ramos"].items():
            print(f"{recuo}  [{valor}]")
            imprimir_arvore(filho, recuo + "    ")
    else:
        limite = no["divisao"]["limite"]
        print(f"{recuo}  [<= {limite}]")
        imprimir_arvore(no["esquerda"], recuo + "    ")
        print(f"{recuo}  [> {limite}]")
        imprimir_arvore(no["direita"], recuo + "    ")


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

score_credito = [
    {"renda": 6000, "idade": 30, "score_credito": 720, "divida_atual": 20, "historico_pagamentos": "bom", "classe": "aprovado"},
    {"renda": 4000, "idade": 45, "score_credito": 680, "divida_atual": 25, "historico_pagamentos": "excelente", "classe": "negado"},
    {"renda": 8000, "idade": 28, "score_credito": 750, "divida_atual": 15, "historico_pagamentos": "excelente", "classe": "aprovado"},
    {"renda": 3000, "idade": 35, "score_credito": 650, "divida_atual": 40, "historico_pagamentos": "bom", "classe": "negado"},
    {"renda": 5000, "idade": 50, "score_credito": 700, "divida_atual": 10, "historico_pagamentos": "excelente", "classe": "aprovado"},
    {"renda": 5000, "idade": 50, "score_credito": 700, "divida_atual": 10, "historico_pagamentos": "excelente", "classe": "aprovado"},
]

caracteristicas_score = [
    "renda",
    "idade",
    "score_credito",
    "divida_atual",
    "historico_pagamentos",
]

arvore_score_credito = C45(
    score_credito,
    caracteristicas_score,
    "classe",
    min_samples=1,
    min_gain=0.01
)

def imprimir_arvore(no, recuo=""):
    if "classe" in no:
        print(f"{recuo}-> {no['classe']}")
        return

    print(f"{recuo}{no['caracteristica']}")
    if "ramos" in no:
        for valor, filho in no["ramos"].items():
            print(f"{recuo}  [{valor}]")
            imprimir_arvore(filho, recuo + "    ")
    else:
        limite = no["divisao"]["limite"]
        print(f"{recuo}  [<= {limite}]")
        imprimir_arvore(no["esquerda"], recuo + "    ")
        print(f"{recuo}  [> {limite}]")
        imprimir_arvore(no["direita"], recuo + "    ")


print("Árvore de decisão de Score de Crédito (C4.5):")
imprimir_arvore(arvore_score_credito)

# Gera uma imagem da árvore de triagem com Graphviz.
visualizar_arvore(
    arvore_score_credito,
    nome_arquivo=str(Path(__file__).with_name("arvore_score_credito")),
    formato="png",
)


# Segmentação baseada em comportamento de compra
def segmentar_cliente(cliente):
    """Aplica a regra original dos segmentos, na mesma ordem de prioridade."""
    if cliente["tempo_cliente"] <= 3:
        return "Novo"
    if (
        cliente["compras_mensais"] > 5
        and cliente["valor_medio_pedido"] > 200
    ):
        return "VIP"
    if (
        cliente["dias_ultima_compra"] > 90
        and cliente["valor_total"] > 1000
    ):
        return "Em_risco"
    if (
        cliente["compras_mensais"] > 2
        and cliente["tempo_cliente"] > 12
    ):
        return "Frequente"
    if (
        cliente["compras_mensais"] <= 2
        and cliente["valor_total"] > 500
    ):
        return "Ocasional"
    return "Frequente"


clientes_segmentos = [
    {"compras_mensais": 8, "valor_medio_pedido": 260, "tempo_cliente": 24, "valor_total": 2080, "dias_ultima_compra": 10},
    {"compras_mensais": 6, "valor_medio_pedido": 220, "tempo_cliente": 18, "valor_total": 1320, "dias_ultima_compra": 20},
    {"compras_mensais": 10, "valor_medio_pedido": 350, "tempo_cliente": 36, "valor_total": 3500, "dias_ultima_compra": 5},
    {"compras_mensais": 4, "valor_medio_pedido": 120, "tempo_cliente": 18, "valor_total": 480, "dias_ultima_compra": 15},
    {"compras_mensais": 3, "valor_medio_pedido": 150, "tempo_cliente": 24, "valor_total": 450, "dias_ultima_compra": 35},
    {"compras_mensais": 5, "valor_medio_pedido": 180, "tempo_cliente": 15, "valor_total": 900, "dias_ultima_compra": 30},
    {"compras_mensais": 2, "valor_medio_pedido": 300, "tempo_cliente": 10, "valor_total": 600, "dias_ultima_compra": 25},
    {"compras_mensais": 1, "valor_medio_pedido": 700, "tempo_cliente": 8, "valor_total": 700, "dias_ultima_compra": 40},
    {"compras_mensais": 2, "valor_medio_pedido": 400, "tempo_cliente": 20, "valor_total": 800, "dias_ultima_compra": 50},
    {"compras_mensais": 1, "valor_medio_pedido": 90, "tempo_cliente": 18, "valor_total": 90, "dias_ultima_compra": 120},
    {"compras_mensais": 2, "valor_medio_pedido": 650, "tempo_cliente": 30, "valor_total": 1300, "dias_ultima_compra": 100},
    {"compras_mensais": 1, "valor_medio_pedido": 1200, "tempo_cliente": 40, "valor_total": 1200, "dias_ultima_compra": 95},
    {"compras_mensais": 0, "valor_medio_pedido": 0, "tempo_cliente": 1, "valor_total": 0, "dias_ultima_compra": 0},
    {"compras_mensais": 1, "valor_medio_pedido": 80, "tempo_cliente": 2, "valor_total": 80, "dias_ultima_compra": 5},
    {"compras_mensais": 0, "valor_medio_pedido": 0, "tempo_cliente": 3, "valor_total": 0, "dias_ultima_compra": 1},
]

exemplos_segmentos = [
    {**cliente, "classe": segmentar_cliente(cliente)}
    for cliente in clientes_segmentos
]

caracteristicas_segmentos = [
    "compras_mensais",
    "valor_medio_pedido",
    "tempo_cliente",
    "valor_total",
    "dias_ultima_compra",
]
arvore_segmentos = CART(
    exemplos_segmentos,
    caracteristicas_segmentos,
    "classe",
    min_samples=1,
    min_gain=0.01,
)


def prever_segmento(cliente):
    return CART_prever(arvore_segmentos, cliente)


def CART_prever(no, cliente):
    if "classe" in no:
        return no["classe"]

    caracteristica = no["caracteristica"]
    divisao = no["divisao"]
    if divisao["tipo"] == "numerica":
        vai_para_esquerda = (
            cliente[caracteristica] <= divisao["limite"]
        )
    else:
        vai_para_esquerda = (
            cliente[caracteristica] in divisao["valores_esquerda"]
        )
    filho = no["esquerda"] if vai_para_esquerda else no["direita"]
    return CART_prever(filho, cliente)


print("Árvore de decisão de segmentos (CART):")
for cliente in clientes_segmentos:
    print(
        f"{segmentar_cliente(cliente)} -> "
        f"{prever_segmento(cliente)}"
    )

# Gera uma imagem da árvore de segmentos com Graphviz.
visualizar_arvore(
    arvore_segmentos,
    nome_arquivo=str(Path(__file__).with_name("arvore_segmentos")),
    formato="png",
)

class DetectorFraudeArvore:
    def __init__(self):
        self.arvore = ArvoreDecisao(
            criterio='gini',
            max_profundidade=8,
            min_amostras_folha=50,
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