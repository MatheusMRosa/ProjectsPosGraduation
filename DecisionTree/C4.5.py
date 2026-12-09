from collections import Counter
from math import log2
from numbers import Real


def _entropia(exemplos, classe_alvo):
    contagens = Counter(exemplo[classe_alvo] for exemplo in exemplos)
    total = len(exemplos)
    return -sum(
        (quantidade / total) * log2(quantidade / total)
        for quantidade in contagens.values()
    )


def _avaliar_divisao(exemplos, grupos, classe_alvo, divisao):
    total = len(exemplos)
    ganho = _entropia(exemplos, classe_alvo) - sum(
        len(grupo) / total * _entropia(grupo, classe_alvo)
        for grupo in grupos
    )
    informacao_divisao = -sum(
        (len(grupo) / total) * log2(len(grupo) / total)
        for grupo in grupos
        if grupo
    )
    if informacao_divisao == 0:
        return None

    return {
        "ganho": ganho,
        "razao": ganho / informacao_divisao,
        "divisao": divisao,
        "grupos": grupos,
    }


def _melhor_divisao_da_caracteristica(exemplos, caracteristica, classe_alvo):
    valores = list(dict.fromkeys(exemplo[caracteristica] for exemplo in exemplos))
    numerica = all(
        isinstance(valor, Real) and not isinstance(valor, bool) for valor in valores
    )
    candidatas = []

    if numerica:
        ordenados = sorted(valores)
        for esquerdo, direito in zip(ordenados, ordenados[1:]):
            limite = (esquerdo + direito) / 2
            esquerda = [
                exemplo for exemplo in exemplos
                if exemplo[caracteristica] <= limite
            ]
            direita = [
                exemplo for exemplo in exemplos
                if exemplo[caracteristica] > limite
            ]
            candidata = _avaliar_divisao(
                exemplos,
                [esquerda, direita],
                classe_alvo,
                {"tipo": "numerica", "limite": limite},
            )
            if candidata is not None:
                candidatas.append(candidata)
    else:
        grupos = {}
        for exemplo in exemplos:
            grupos.setdefault(exemplo[caracteristica], []).append(exemplo)
        candidata = _avaliar_divisao(
            exemplos,
            list(grupos.values()),
            classe_alvo,
            {"tipo": "categorica", "valores": list(grupos)},
        )
        if candidata is not None:
            candidatas.append(candidata)

    if not candidatas:
        return None
    return max(candidatas, key=lambda candidata: candidata["razao"])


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
    if "ramos" in node:
        filho = node["ramos"].get(exemplo[caracteristica])
    elif exemplo[caracteristica] <= node["divisao"]["limite"]:
        filho = node["esquerda"]
    else:
        filho = node["direita"]
    if filho is None:
        return node["classe_padrao"]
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
        if "ramos" in atual:
            for valor, filho in atual["ramos"].items():
                exemplos_filho = [
                    exemplo
                    for exemplo in exemplos_validacao
                    if exemplo[caracteristica] == valor
                ]
                podar(filho, exemplos_filho)
        else:
            limite = atual["divisao"]["limite"]
            esquerda = [
                exemplo
                for exemplo in exemplos_validacao
                if exemplo[caracteristica] <= limite
            ]
            direita = [
                exemplo
                for exemplo in exemplos_validacao
                if exemplo[caracteristica] > limite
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


def C45(exemplos, caracteristicas, classe_alvo, min_samples=10, min_gain=0.01):
    """Constrói uma árvore C4.5 com razão de ganho e atributos categóricos/numéricos.

    Exemplos são dicionários com as características e a classe. Folhas têm
    ``{"classe": valor}``; nós categóricos têm ``ramos`` e nós numéricos
    têm ``limite``, ``esquerda`` e ``direita``. Nós incluem ``n_samples`` e
    ``information_gain`` e ``classe_padrao``; ``min_samples`` e ``min_gain``
    aplicam pré-poda.
    """
    exemplos = list(exemplos)
    if not exemplos:
        raise ValueError("C4.5 precisa de pelo menos um exemplo.")

    caracteristicas = list(dict.fromkeys(caracteristicas))

    def construir(amostras):
        classes = [exemplo[classe_alvo] for exemplo in amostras]
        classe_padrao = Counter(classes).most_common(1)[0][0]
        if all(classe == classes[0] for classe in classes):
            return {"classe": classes[0]}

        candidatas = []
        for caracteristica in caracteristicas:
            divisao = _melhor_divisao_da_caracteristica(
                amostras, caracteristica, classe_alvo
            )
            if divisao is not None:
                candidatas.append((caracteristica, divisao))

        com_ganho = [
            candidata
            for candidata in candidatas
            if candidata[1]["ganho"] > 0
        ]
        if not com_ganho:
            return {"classe": classe_padrao}

        ganho_medio = sum(
            divisao["ganho"] for _, divisao in com_ganho
        ) / len(com_ganho)
        elegiveis = [
            candidata
            for candidata in com_ganho
            if candidata[1]["ganho"] >= ganho_medio
        ]
        caracteristica, melhor = max(
            elegiveis, key=lambda candidata: candidata[1]["razao"]
        )

        metadados_no = {
            "n_samples": len(amostras),
            "information_gain": melhor["ganho"],
        }
        if not deve_dividir(metadados_no, min_samples, min_gain):
            return {"classe": classe_padrao}

        no = {
            "caracteristica": caracteristica,
            "divisao": melhor["divisao"],
            **metadados_no,
            "classe_padrao": classe_padrao,
        }
        if melhor["divisao"]["tipo"] == "numerica":
            no["esquerda"] = construir(melhor["grupos"][0])
            no["direita"] = construir(melhor["grupos"][1])
        else:
            no["ramos"] = {
                valor: construir(grupo)
                for valor, grupo in zip(
                    melhor["divisao"]["valores"], melhor["grupos"]
                )
            }
        return no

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
    elif "ramos" in node:
        filhos = list(node["ramos"].values())
        if not filhos:
            raise ValueError("Um nó de decisão precisa ter pelo menos um ramo.")
        resultados = [analisar_complexidade(filho) for filho in filhos]
        profundidade = 1 + max(
            resultado["profundidade"] for resultado in resultados
        )
        folhas = sum(resultado["numero_folhas"] for resultado in resultados)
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