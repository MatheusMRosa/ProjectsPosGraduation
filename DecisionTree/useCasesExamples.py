# Características: idade, pressão_sistólica, frequência_cardíaca, temperatura
# Classes: emergência, urgente, normal
from DecisionTree.dicisionTree import ArvoreDecisao


regras_triagem = [
"SE pressão_sistólica > 180 OU pressão_sistólica < 90 ENTÃO emergência",
"SE frequência_cardíaca > 120 E idade > 65 ENTÃO urgente",
"SE temperatura > 39 ENTÃO urgente",
"SENÃO normal"
]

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