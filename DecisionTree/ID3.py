from collections import Counter
from math import log2


def _entropia(exemplos, classe_alvo):
    contagens = Counter(exemplo[classe_alvo] for exemplo in exemplos)
    total = len(exemplos)
    return -sum(
        (quantidade / total) * log2(quantidade / total)
        for quantidade in contagens.values()
    )


def _ganho_informacao(exemplos, caracteristica, classe_alvo):
    grupos = {}
    for exemplo in exemplos:
        grupos.setdefault(exemplo[caracteristica], []).append(exemplo)

    entropia_condicional = sum(
        (len(grupo) / len(exemplos)) * _entropia(grupo, classe_alvo)
        for grupo in grupos.values()
    )
    return _entropia(exemplos, classe_alvo) - entropia_condicional


def _classe_mais_comum(exemplos, classe_alvo):
    return Counter(exemplo[classe_alvo] for exemplo in exemplos).most_common(1)[0][0]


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
    filho = node["ramos"].get(exemplo[node["caracteristica"]])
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
        for valor, filho in atual["ramos"].items():
            exemplos_filho = [
                exemplo
                for exemplo in exemplos_validacao
                if exemplo[caracteristica] == valor
            ]
            podar(filho, exemplos_filho)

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


def ID3(exemplos, caracteristicas, classe_alvo, min_samples=10, min_gain=0.01):
    """Constrói uma árvore ID3 a partir de exemplos categóricos.

    Cada exemplo deve ser um dicionário contendo as características e a classe.
    Uma folha tem o formato ``{"classe": valor}``; um nó tem o formato
    ``{"caracteristica": nome, "ramos": {valor: subarvore}}`` e inclui
    ``n_samples``, ``information_gain`` e ``classe_padrao``. Os limites
    ``min_samples`` e ``min_gain`` aplicam pré-poda durante a construção.
    """
    exemplos = list(exemplos)
    if not exemplos:
        raise ValueError("ID3 precisa de pelo menos um exemplo.")

    caracteristicas = list(dict.fromkeys(caracteristicas))
    valores_por_caracteristica = {
        caracteristica: list(
            dict.fromkeys(exemplo[caracteristica] for exemplo in exemplos)
        )
        for caracteristica in caracteristicas
    }

    def construir(amostras, caracteristicas_disponiveis):
        classes = [exemplo[classe_alvo] for exemplo in amostras]
        if all(classe == classes[0] for classe in classes):
            return {"classe": classes[0]}

        classe_padrao = _classe_mais_comum(amostras, classe_alvo)
        if not caracteristicas_disponiveis:
            return {"classe": classe_padrao}

        ganhos = [
            (
                caracteristica,
                _ganho_informacao(amostras, caracteristica, classe_alvo),
            )
            for caracteristica in caracteristicas_disponiveis
        ]
        melhor_caracteristica, ganho = max(ganhos, key=lambda item: item[1])
        metadados_no = {
            "n_samples": len(amostras),
            "information_gain": ganho,
        }
        if not deve_dividir(metadados_no, min_samples, min_gain):
            return {"classe": classe_padrao}

        restantes = [
            caracteristica
            for caracteristica in caracteristicas_disponiveis
            if caracteristica != melhor_caracteristica
        ]
        ramos = {}
        for valor in valores_por_caracteristica[melhor_caracteristica]:
            exemplos_valor = [
                exemplo
                for exemplo in amostras
                if exemplo[melhor_caracteristica] == valor
            ]
            if exemplos_valor:
                ramos[valor] = construir(exemplos_valor, restantes)
            else:
                ramos[valor] = {"classe": classe_padrao}

        return {
            "caracteristica": melhor_caracteristica,
            **metadados_no,
            "classe_padrao": classe_padrao,
            "ramos": ramos,
        }

    return construir(exemplos, caracteristicas)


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
        filhos = list(node["ramos"].values())
        if not filhos:
            raise ValueError("Um nó de decisão precisa ter pelo menos um ramo.")
        resultados = [analisar_complexidade(filho) for filho in filhos]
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
