
class NoArvore:
    def __init__(self):
        self.caracteristica = None # Índice da característica para divisão
        self.limiar = None # Valor limiar para divisão
        self.classe_predita = None # Classe predita (só para folhas)
        self.esquerda = None # Subárvore esquerda
        self.direita = None # Subárvore direita
        self.n_amostras = 0 # Número de amostras no nó
        self.impureza = 0.0 # Valor de impureza do nó
        self.profundidade = 0 # Profundidade do nó