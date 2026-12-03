from naive_bayes import NaiveBayesAvancado
# Para dados de altura e peso
modelo = NaiveBayesAvancado(variante='gaussiano')
# modelo.ajustar(X_continuo, y)
# O modelo assume:
# P(altura|classe) ~ N(μ, σ²)
# P(peso|classe) ~ N(μ, σ²)

# Para análise de texto com TF-IDF
modelo = NaiveBayesAvancado(variante='multinomial', alpha=1.0)
# alpha: parâmetro de suavização de Laplace
# Valores típicos: 0.1 a 2.0

# Para dados binários (tem sintoma: sim/não)
modelo = NaiveBayesAvancado(variante='bernoulli', alpha=1.0)
# Automaticamente binariza dados contínuos se necessário

# Para datasets com classes raras
modelo = NaiveBayesAvancado(variante='complement', alpha=1.0)
# Especialmente útil quando uma classe tem muito mais exemplos