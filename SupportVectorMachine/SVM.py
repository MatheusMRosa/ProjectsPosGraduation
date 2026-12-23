class SVM:
    """Support Vector Machine scaffold; the SMO optimizer is not implemented yet."""

    def __init__(self, C=1.0, tolerancia=0.001, num_iteracoes=1000):
        if C <= 0:
            raise ValueError("C precisa ser maior que zero.")
        if tolerancia <= 0:
            raise ValueError("tolerancia precisa ser maior que zero.")
        if num_iteracoes <= 0:
            raise ValueError("num_iteracoes precisa ser maior que zero.")

        self.C = C
        self.tolerancia = tolerancia
        self.num_iteracoes = num_iteracoes
        self.multiplicadores_lagrange = None
        self.bias = None
        self.vetores_suporte = None

    def ajustar(self, X, y):
        """Train the model once the SMO optimizer has been implemented."""
        self._otimizar_smo(X, y)
        return self

    def _otimizar_smo(self, X, y):
        raise NotImplementedError(
            "O otimizador SMO ainda não foi implementado."
        )

    def predizer(self, X):
        """Predict labels after training and implementing the decision function."""
        raise NotImplementedError(
            "A função de decisão ainda não foi implementada."
        )
