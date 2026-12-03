import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)
from sklearn.utils.validation import check_X_y


class NaiveBayesAvancado:
    """Treina variantes de Naive Bayes, compara hiperparâmetros e avalia resultados."""

    def __init__(self, variante="gaussiano", alpha=1.0, random_state=42):
        variantes = {
            "gaussiano": "gaussian",
            "gaussian": "gaussian",
            "multinomial": "multinomial",
            "bernoulli": "bernoulli",
            "categorical": "categorical",
            "complement": "complement",
        }
        if variante not in variantes:
            nomes = ", ".join(variantes)
            raise ValueError(f"variante deve ser uma destas opções: {nomes}.")
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(
            alpha, (int, float, np.integer, np.floating)
        ):
            raise TypeError("alpha deve ser um número.")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha deve ser um número finito não negativo.")

        self.variante = variantes[variante]
        self.alpha = float(alpha)
        self.random_state = random_state
        self.modelo_ = None
        self.busca_ = None
        self.pontuacoes_cv_ = None
        self.media_cv_ = None
        self.desvio_padrao_cv_ = None
        self.melhores_parametros_ = {}
        self._min_categorias = None

    def _preparar_dados(self, X, y):
        X, y = check_X_y(X, y, dtype="numeric", accept_sparse="csr")

        if np.unique(y).size < 2:
            raise ValueError("y precisa conter pelo menos duas classes.")

        if sparse.issparse(X) and self.variante in ("gaussian", "categorical"):
            raise ValueError(
                f"A variante {self.variante} exige uma matriz densa."
            )

        if self.variante in ("multinomial", "categorical", "complement"):
            valores = X.data if sparse.issparse(X) else X
            if np.any(valores < 0):
                raise ValueError(
                    f"A variante {self.variante} exige características não negativas."
                )

        if self.variante == "categorical":
            if not np.all(np.equal(X, np.floor(X))):
                raise ValueError(
                    "A variante categorical exige valores inteiros não negativos."
                )
            self._min_categorias = np.max(X, axis=0).astype(np.int64) + 1
            X = X.astype(np.int64)

        return X, y

    def _criar_modelo(self):
        if self.variante == "categorical":
            return CategoricalNB(
                alpha=self.alpha, min_categories=self._min_categorias
            )

        modelos = {
            "gaussian": GaussianNB(),
            "multinomial": MultinomialNB(alpha=self.alpha),
            "bernoulli": BernoulliNB(alpha=self.alpha, binarize=0.0),
            "complement": ComplementNB(alpha=self.alpha),
        }
        return modelos[self.variante]

    def _grade_parametros(self):
        if self.variante == "gaussian":
            return {"var_smoothing": np.logspace(-12, -7, 6)}
        return {"alpha": [0.1, 0.5, 1.0, 2.0]}

    @staticmethod
    def _validar_numero_folds(n_folds, menor_classe):
        if not isinstance(n_folds, (int, np.integer)) or isinstance(
            n_folds, (bool, np.bool_)
        ):
            raise TypeError("n_folds deve ser um número inteiro.")
        if n_folds < 2:
            raise ValueError("n_folds deve ser pelo menos 2.")
        if menor_classe < n_folds:
            raise ValueError(
                "Cada classe precisa ter pelo menos n_folds exemplos "
                "para a validação cruzada estratificada."
            )

    def ajustar(self, X, y, validacao_cruzada=True, n_folds=5):
        """Ajusta o modelo e, opcionalmente, estima a acurácia com validação aninhada."""
        if not isinstance(validacao_cruzada, (bool, np.bool_)):
            raise TypeError("validacao_cruzada deve ser True ou False.")

        X, y = self._preparar_dados(X, y)
        contagens = np.unique(y, return_counts=True)[1]
        menor_classe = int(contagens.min())

        self.pontuacoes_cv_ = None
        self.media_cv_ = None
        self.desvio_padrao_cv_ = None
        self.melhores_parametros_ = {}
        self.busca_ = None

        if validacao_cruzada:
            self._validar_numero_folds(n_folds, menor_classe)
            menor_classe_treino = menor_classe - math.ceil(
                menor_classe / n_folds
            )
            if menor_classe_treino < 2:
                raise ValueError(
                    "Há poucos exemplos por classe para otimizar hiperparâmetros "
                    "dentro da validação cruzada. Use mais dados ou desative "
                    "validacao_cruzada."
                )

            folds_internos = min(3, menor_classe_treino)
            cv_externo = StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=self.random_state
            )
            cv_interno = StratifiedKFold(
                n_splits=folds_internos,
                shuffle=True,
                random_state=self.random_state,
            )
            busca_para_avaliacao = GridSearchCV(
                self._criar_modelo(),
                self._grade_parametros(),
                scoring="accuracy",
                cv=cv_interno,
                error_score="raise",
            )
            self.pontuacoes_cv_ = cross_val_score(
                busca_para_avaliacao,
                X,
                y,
                scoring="accuracy",
                cv=cv_externo,
                error_score="raise",
            )
            self.media_cv_ = float(self.pontuacoes_cv_.mean())
            self.desvio_padrao_cv_ = float(self.pontuacoes_cv_.std())

            folds_finais = min(3, menor_classe)
            self.busca_ = GridSearchCV(
                self._criar_modelo(),
                self._grade_parametros(),
                scoring="accuracy",
                cv=StratifiedKFold(
                    n_splits=folds_finais,
                    shuffle=True,
                    random_state=self.random_state,
                ),
                error_score="raise",
            )
            self.busca_.fit(X, y)
            self.modelo_ = self.busca_.best_estimator_
            self.melhores_parametros_ = dict(self.busca_.best_params_)
        else:
            self.modelo_ = self._criar_modelo()
            self.modelo_.fit(X, y)

        return self

    @staticmethod
    def selecao_caracteristicas_naive_bayes(X, y, k=10, metodo="chi2"):
        """
        Retorna as k características mais relevantes como uma matriz reduzida.

        Para mutual_info, colunas com valores inteiros são tratadas como
        discretas e as demais como contínuas.
        """
        X, y = check_X_y(X, y, dtype="numeric", accept_sparse="csr")
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
            raise TypeError("k deve ser um número inteiro.")
        if k < 1 or k > X.shape[1]:
            raise ValueError("k deve estar entre 1 e o número de características.")
        if np.unique(y).size < 2:
            raise ValueError("y precisa conter pelo menos duas classes.")

        metodo = metodo.strip().lower()
        if metodo in ("chi2", "qui-quadrado", "qui quadrado"):
            valores = X.data if sparse.issparse(X) else X
            if np.any(valores < 0):
                raise ValueError("Chi-quadrado exige características não negativas.")
            pontuacao = chi2
        elif metodo in ("mutual_info", "informacao mutua", "informação mútua"):
            if sparse.issparse(X):
                discretas = "auto"
            else:
                discretas = np.all(np.equal(X, np.floor(X)), axis=0)

            def pontuar_informacao_mutua(dados, classes):
                return mutual_info_classif(
                    dados,
                    classes,
                    discrete_features=discretas,
                    random_state=42,
                )

            pontuacao = pontuar_informacao_mutua
        else:
            raise ValueError(
                "metodo deve ser 'chi2' ou 'mutual_info' ('informação mútua')."
            )

        seletor = SelectKBest(score_func=pontuacao, k=k)
        return seletor.fit_transform(X, y)

    def curva_aprendizagem(self, X, y, n_folds=5):
        """Plota as acurácias de treino e validação para diferentes tamanhos de dados."""
        X, y = self._preparar_dados(X, y)
        contagens = np.unique(y, return_counts=True)[1]
        self._validar_numero_folds(n_folds, int(contagens.min()))

        maior_tamanho_treino = len(y) - math.ceil(len(y) / n_folds)
        menor_tamanho_treino = np.unique(y).size
        if maior_tamanho_treino < menor_tamanho_treino:
            raise ValueError(
                "Há poucos exemplos para calcular a curva de aprendizagem."
            )

        tamanhos = np.unique(
            np.linspace(menor_tamanho_treino, maior_tamanho_treino, 5, dtype=int)
        )
        modelo = self.modelo_ if self.modelo_ is not None else self._criar_modelo()
        tamanhos, pontuacoes_treino, pontuacoes_validacao = learning_curve(
            modelo,
            X,
            y,
            train_sizes=tamanhos,
            cv=StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=self.random_state
            ),
            scoring="accuracy",
            shuffle=True,
            random_state=self.random_state,
            error_score="raise",
        )

        media_treino = pontuacoes_treino.mean(axis=1)
        media_validacao = pontuacoes_validacao.mean(axis=1)
        figura, eixo = plt.subplots()
        eixo.plot(tamanhos, media_treino, marker="o", label="Treino")
        eixo.plot(tamanhos, media_validacao, marker="o", label="Validação")
        eixo.fill_between(
            tamanhos,
            media_treino - pontuacoes_treino.std(axis=1),
            media_treino + pontuacoes_treino.std(axis=1),
            alpha=0.15,
        )
        eixo.fill_between(
            tamanhos,
            media_validacao - pontuacoes_validacao.std(axis=1),
            media_validacao + pontuacoes_validacao.std(axis=1),
            alpha=0.15,
        )
        eixo.set(
            title="Curva de aprendizagem",
            xlabel="Número de exemplos de treino",
            ylabel="Acurácia",
        )
        eixo.legend()
        figura.tight_layout()

        resultados = {
            "tamanhos": tamanhos,
            "acuracia_treino": pontuacoes_treino,
            "acuracia_validacao": pontuacoes_validacao,
        }
        return figura, eixo, resultados
