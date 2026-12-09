from collections import Counter
from itertools import combinations
from math import log2
from numbers import Real


def _entropia(exemplos, classe_alvo):
    contagens = Counter(exemplo[classe_alvo] for exemplo in exemplos)
    total = len(exemplos)
    return -sum(
        (quantidade / total) * log2(quantidade / total)
        for quantidade in contagens.values()
    )


def _ganho_informacao(exemplos, grupos, classe_alvo):
    total = len(exemplos)
    return _entropia(exemplos, classe_alvo) - sum(
        len(grupo) / total * _entropia(grupo, classe_alvo)
        for grupo in grupos
    )


def _gini(exemplos, classe_alvo):
    contagens = Counter(exemplo[classe_alvo] for exemplo in exemplos)
    total = len(exemplos)
    return 1 - sum((quantidade / total) ** 2 for quantidade in contagens.values())


def _melhor_divisao(exemplos, caracteristicas, classe_alvo):
    gini_atual = _gini(exemplos, classe_alvo)
    melhor_ganho = 0
    melhor = None

    for caracteristica in caracteristicas:
        valores = list(dict.fromkeys(exemplo[caracteristica] for exemplo in exemplos))
        numericos = all(
            isinstance(valor, Real) and not isinstance(valor, bool)
            for valor in valores
        )

        if numericos:
            valores_ordenados = sorted(valores)
            divisores = (
                (
                    {"tipo": "numerica", "limite": (esquerdo + direito) / 2},
                    lambda valor, limite=(esquerdo + direito) / 2: valor <= limite,
                )
                for esquerdo, direito in zip(
                    valores_ordenados, valores_ordenados[1:]
                )
            )
        else:
            divisores = (
                (
                    {
                        "tipo": "categorica",
                        "valores_esquerda": subconjunto,
                    },
                    lambda valor, conjunto=frozenset(subconjunto): valor in conjunto,
                )
                for tamanho in range(1, len(valores))
                for subconjunto in combinations(valores, tamanho)
                if valores[0] in subconjunto
            )

        for divisao, pertence_esquerda in divisores:
            esquerda = [
                exemplo
                for exemplo in exemplos
                if pertence_esquerda(exemplo[caracteristica])
            ]
            direita = [
                exemplo
                for exemplo in exemplos
                if not pertence_esquerda(exemplo[caracteristica])
            ]
            if not esquerda or not direita:
                continue

            gini_divisao = (
                len(esquerda) / len(exemplos) * _gini(esquerda, classe_alvo)
                + len(direita) / len(exemplos) * _gini(direita, classe_alvo)
            )
            ganho = gini_atual - gini_divisao
            if ganho > melhor_ganho:
                melhor_ganho = ganho
                melhor = (caracteristica, divisao, esquerda, direita, ganho)

    return melhor


def deve_dividir(node, min_samples=10, min_gain=0.01):
    """Indica se um nó interno atende aos limites mínimos para continuar dividindo."""
    if "classe" in node:
        return False
    if node["n_samples"] < min_samples:
        return False
    if node["information_gain"] < min_gain:
        return False
    return True


def _prever(node, exemplo):
    if "classe" in node:
        return node["classe"]

    caracteristica = node["caracteristica"]
    divisao = node["divisao"]
    if divisao["tipo"] == "numerica":
        vai_para_esquerda = exemplo[caracteristica] <= divisao["limite"]
    else:
        vai_para_esquerda = (
            exemplo[caracteristica] in divisao["valores_esquerda"]
        )
    filho = node["esquerda"] if vai_para_esquerda else node["direita"]
    return _prever(filho, exemplo)


def reduced_error_pruning(node, validation_set, classe_alvo):
    """Poda ``node`` in-place usando validação rotulada e retorna a mesma árvore.

    Ramos são removidos quando substituí-los pela classe padrão do nó não
    aumenta o número de erros no conjunto de validação.
    """
    validacao = list(validation_set)

    def podar(atual, exemplos_validacao):
        if "classe" in atual:
            return

        caracteristica = atual["caracteristica"]
        divisao = atual["divisao"]
        if divisao["tipo"] == "numerica":
            separar_esquerda = lambda exemplo: (
                exemplo[caracteristica] <= divisao["limite"]
            )
        else:
            valores_esquerda = divisao["valores_esquerda"]
            separar_esquerda = lambda exemplo: (
                exemplo[caracteristica] in valores_esquerda
            )

        esquerda = [
            exemplo
            for exemplo in exemplos_validacao
            if separar_esquerda(exemplo)
        ]
        direita = [
            exemplo
            for exemplo in exemplos_validacao
            if not separar_esquerda(exemplo)
        ]
        podar(atual["esquerda"], esquerda)
        podar(atual["direita"], direita)

        erro_original = sum(
            _prever(atual, exemplo) != exemplo[classe_alvo]
            for exemplo in exemplos_validacao
        )
        estado_original = dict(atual)
        atual.clear()
        atual["classe"] = estado_original["classe_padrao"]
        erro_podado = sum(
            atual["classe"] != exemplo[classe_alvo]
            for exemplo in exemplos_validacao
        )
        if erro_podado > erro_original:
            atual.clear()
            atual.update(estado_original)

    podar(node, validacao)
    return node


def CART(exemplos, caracteristicas, classe_alvo, min_samples=10, min_gain=0.01):
    """Constrói uma árvore de classificação CART usando divisões binárias.

    Cada exemplo deve ser um dicionário com as características e a classe.
    Folhas têm o formato ``{"classe": valor}``. Nós numéricos guardam um
    limite; nós categóricos guardam os valores encaminhados à esquerda.
    Nós incluem ``n_samples``, ``information_gain``, ``gini_gain`` e
    ``classe_padrao``. ``min_samples`` e ``min_gain`` aplicam pré-poda.
    """
    exemplos = list(exemplos)
    if not exemplos:
        raise ValueError("CART precisa de pelo menos um exemplo.")

    caracteristicas = list(dict.fromkeys(caracteristicas))

    def construir(amostras):
        classes = [exemplo[classe_alvo] for exemplo in amostras]
        classe_padrao = Counter(classes).most_common(1)[0][0]
        if all(classe == classes[0] for classe in classes):
            return {"classe": classes[0]}

        melhor = _melhor_divisao(amostras, caracteristicas, classe_alvo)
        if melhor is None:
            return {"classe": classe_padrao}

        caracteristica, divisao, esquerda, direita, gini_gain = melhor
        metadados_no = {
            "n_samples": len(amostras),
            "information_gain": _ganho_informacao(
                amostras, [esquerda, direita], classe_alvo
            ),
        }
        if not deve_dividir(metadados_no, min_samples, min_gain):
            return {"classe": classe_padrao}

        return {
            "caracteristica": caracteristica,
            "divisao": divisao,
            **metadados_no,
            "gini_gain": gini_gain,
            "classe_padrao": classe_padrao,
            "esquerda": construir(esquerda),
            "direita": construir(direita),
        }

    return construir(exemplos)


def analisar_complexidade(node):
    """Retorna profundidade, folhas, interpretabilidade e complexidade.

    A profundidade conta decisões desde a raiz (uma folha isolada tem
    profundidade zero). Profundidades abaixo de 5, de 5 a 10 e acima de 10
    são classificadas como muito, moderadamente e pouco interpretáveis.
    Até 19 folhas a árvore é simples; de 20 a 100, moderada; acima de 100,
    complexa.
    """
    if "classe" in node:
        profundidade, folhas = 0, 1
    else:
        resultados = [
            analisar_complexidade(node["esquerda"]),
            analisar_complexidade(node["direita"]),
        ]
        profundidade = 1 + max(
            resultado["profundidade"] for resultado in resultados
        )
        folhas = sum(resultado["numero_folhas"] for resultado in resultados)

    if profundidade < 5:
        interpretabilidade = "Muito interpretável"
    elif profundidade <= 10:
        interpretabilidade = "Moderadamente interpretável"
    else:
        interpretabilidade = "Difícil de interpretar"

    if folhas < 20:
        complexidade = "Simples"
    elif folhas <= 100:
        complexidade = "Moderado"
    else:
        complexidade = "Complexo"

    return {
        "profundidade": profundidade,
        "numero_folhas": folhas,
        "interpretabilidade": interpretabilidade,
        "complexidade": complexidade,
    }
