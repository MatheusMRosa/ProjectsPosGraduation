# Configurações recomendadas para reprodutibilidade
import numpy as np
import matplotlib.pyplot as plt
import warnings

np.random.seed(42)  # Reprodutibilidade
plt.style.use("default")  # Estilo consistente
warnings.filterwarnings("ignore")  # Suprime warnings não-críticos


class NaiveBayesSimples:
    """
    Implementação educativa que foca na compreensão dos conceitos.
    Suporta dados categóricos e contínuos com explicações detalhadas.
    """

    def calcular_probabilidades_priori(self, y):
        """
        P(classe) = contagem_classe / total_exemplos
        Exemplo:
        Se temos 60 emails normais e 40 spam em 100 emails:
        P(normal) = 60/100 = 0.6
        P(spam) = 40/100 = 0.4
        """

        y = np.asarray(y)

        if y.size == 0:
            return {}

        classes, contagens = np.unique(y, return_counts=True)
        total_exemplos = y.size

        # Suavização de Laplace para evitar probabilidades zero
        num_classes = len(classes)
        probabilidades = {
            classe: (contagem + 1) / (total_exemplos + num_classes)
            for classe, contagem in zip(classes, contagens)
        }

        return probabilidades

    def densidade_normal(self, x, media, std):
        """
        f(x) = (1 / (σ√(2π))) * exp(-0.5 * ((x-μ)/σ)²)
        Calcula a densidade de probabilidade assumindo
        distribuição normal dos dados.
        """

        std = float(std)

        # Evita divisão por zero quando todos os valores são iguais
        if std == 0:
            std = 1e-9

        x = np.asarray(x)
        return (1 / (std * np.sqrt(2 * np.pi))) * np.exp(
            -0.5 * ((x - media) / std) ** 2
        )
