from naive_bayes import NaiveBayesAvancado


def mostrar_resultados(nome, variante, X, y, X_teste):
    modelo = NaiveBayesAvancado(variante=variante)
    modelo.ajustar(X, y)

    previsoes = modelo.modelo_.predict(X_teste)
    probabilidades = modelo.modelo_.predict_proba(X_teste)

    print(f"\n=== Naive Bayes {nome} ===")
    print(
        "Acurácia média na validação cruzada: "
        f"{modelo.media_cv_:.2%} ± {modelo.desvio_padrao_cv_:.2%}"
    )
    print("Melhores parâmetros:", modelo.melhores_parametros_)
    print("Classes previstas:", previsoes.tolist())
    print("Probabilidades por classe:", probabilidades.round(3).tolist())


if __name__ == "__main__":
    classes = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

    # Altura e peso para demonstrar a variante gaussiana.
    dados_gaussianos = [
        [1.60, 55],
        [1.62, 58],
        [1.58, 53],
        [1.65, 60],
        [1.63, 57],
        [1.75, 78],
        [1.78, 82],
        [1.72, 74],
        [1.80, 85],
        [1.76, 80],
    ]
    mostrar_resultados(
        "Gaussiano",
        "gaussiano",
        dados_gaussianos,
        classes,
        [[1.61, 56], [1.77, 81]],
    )

    # Contagens de características não negativas para texto.
    dados_contagem = [
        [3, 0, 1],
        [2, 1, 0],
        [4, 0, 1],
        [3, 1, 0],
        [2, 0, 2],
        [0, 3, 1],
        [0, 2, 2],
        [1, 4, 0],
        [0, 3, 2],
        [1, 2, 1],
    ]
    mostrar_resultados(
        "Multinomial",
        "multinomial",
        dados_contagem,
        classes,
        [[3, 0, 1], [0, 3, 1]],
    )

    # Dados binários: cada característica representa presença ou ausência.
    dados_binarios = [
        [1, 0, 0],
        [1, 0, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 1],
        [0, 1, 0],
        [0, 1, 1],
        [0, 1, 0],
    ]
    mostrar_resultados(
        "Bernoulli",
        "bernoulli",
        dados_binarios,
        classes,
        [[1, 0, 1], [0, 1, 1]],
    )

    mostrar_resultados(
        "Complement",
        "complement",
        dados_contagem,
        classes,
        [[3, 0, 1], [0, 3, 1]],
    )
