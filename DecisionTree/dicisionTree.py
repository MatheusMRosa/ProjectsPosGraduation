if __package__:
    from .noDaArvore import NoArvore
else:
    from noDaArvore import NoArvore
import numpy as np

class ArvoreDecisao:
    def __init__(self, criterio='gini', max_profundidade=None,
        min_amostras_divisao=2, min_amostras_folha=1):
        self.criterio = criterio
        self.max_profundidade = max_profundidade
        self.min_amostras_divisao = min_amostras_divisao
        self.min_amostras_folha = min_amostras_folha
        self.raiz = None

    def ajustar(self, X, y):
        self.n_caracteristicas = X.shape[1]
        self.classes = np.unique(y)
        self.raiz = self._construir_arvore(X, y, profundidade=0)

    def _construir_arvore(self, X, y, profundidade):
        n_amostras, n_caracteristicas = X.shape
        n_classes = len(np.unique(y))
        # Verificar critérios de parada
        if (self.max_profundidade is not None and
            profundidade >= self.max_profundidade) or \
            n_classes == 1 or \
            n_amostras < self.min_amostras_divisao:
            return self._criar_folha(y)
        # Encontrar melhor divisão
        melhor_caracteristica, melhor_limiar = self._melhor_divisao(X, y)
        if melhor_caracteristica is None:
            return self._criar_folha(y)
        # Criar nó interno
        no = NoArvore()
        no.caracteristica = melhor_caracteristica
        no.limiar = melhor_limiar
        no.n_amostras = n_amostras
        no.profundidade = profundidade
        # Dividir dados
        indices_esq = X[:, melhor_caracteristica] <= melhor_limiar
        indices_dir = ~indices_esq
        # Construir subárvores recursivamente
        no.esquerda = self._construir_arvore(X[indices_esq], y[indices_esq], profundidade + 1)
        no.direita = self._construir_arvore(X[indices_dir], y[indices_dir], profundidade + 1)
        return no

    def _melhor_divisao(self, X, y):
        melhor_ganho = -1
        melhor_caracteristica = None
        melhor_limiar = None
        for caracteristica in range(self.n_caracteristicas):
            limiares = np.unique(X[:, caracteristica])
            for limiar in limiares:
                ganho = self._calcular_ganho_informacao(X, y, caracteristica, limiar)
                if ganho > melhor_ganho:
                    melhor_ganho = ganho
                    melhor_caracteristica = caracteristica
                    melhor_limiar = limiar
        return melhor_caracteristica, melhor_limiar

    def _calcular_ganho_informacao(self, X, y, caracteristica, limiar):
        # Dividir dados
        indices_esq = X[:, caracteristica] <= limiar
        indices_dir = ~indices_esq
        # Calcular impureza antes da divisão
        impureza_pai = self._calcular_impureza(y)
        # Calcular impureza após divisão
        n = len(y)
        if n == 0:
            return 0
        n_esq = np.sum(indices_esq)
        n_dir = np.sum(indices_dir)
        if n_esq == 0 or n_dir == 0:
            return 0
        impureza_esq = self._calcular_impureza(y[indices_esq])
        impureza_dir = self._calcular_impureza(y[indices_dir])
        impureza_filhos = (n_esq / n) * impureza_esq + (n_dir / n) * impureza_dir
        return impureza_pai - impureza_filhos

    def _calcular_impureza(self, y):
        if self.criterio == 'gini':
            return self._gini(y)
        elif self.criterio == 'entropia':
            return self._entropia(y)
        elif self.criterio == 'erro':
            return self._erro_classificacao(y)

    def _gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probabilidades = counts / len(y)
        return 1 - np.sum(probabilidades ** 2)

    def _entropia(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probabilidades = counts / len(y)
        # Evitar log(0)
        probabilidades = probabilidades[probabilidades > 0]
        return -np.sum(probabilidades * np.log2(probabilidades))

    def _erro_classificacao(self, y):
        classes, counts = np.unique(y, return_counts=True)
        prob_majoritaria = np.max(counts) / len(y)
        return 1 - prob_majoritaria
    
    def predizer(self, X):
        return np.array([self._predizer_amostra(amostra) for amostra in X])

    def _predizer_amostra(self, amostra):
        no = self.raiz
        while not no.eh_folha():
            if amostra[no.caracteristica] <= no.limiar:
                no = no.esquerda
            else:
                no = no.direita
        return no.classe_predita

    def predizer_probabilidades(self, X):
        return np.array([self._predizer_probabilidades_amostra(amostra) for amostra in X])

    def _predizer_probabilidades_amostra(self, amostra):
        no = self.raiz
        while not no.eh_folha():
            if amostra[no.caracteristica] <= no.limiar:
                no = no.esquerda
            else:
                no = no.direita
        return no.distribuicao_classes