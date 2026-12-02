import numpy as np
from LinearRegression.regressao_linear_simples import RegressaoLinearSimples

# Criar dados de exemplo
x = np.array([1, 2, 3, 4, 5])
y = np.array([8, 16, 24, 32, 40])
# Criar e treinar o modelo
modelo = RegressaoLinearSimples()
modelo.ajustar(x, y)
# Fazer predições
nova_predicao = modelo.predizer(np.array([520]))
print(f"Predição para x=520: {nova_predicao[0]}")
# Calcular métricas
metricas = modelo.calcular_metricas(x, y)
print(f"R²: {metricas['R²']:.4f}")

# Dados de exemplo: área da casa vs preço
area = np.array([50, 60, 70, 80, 90, 100, 110, 120])
preco = np.array([150, 180, 210, 240, 270, 300, 330, 360])
# Criar e treinar modelo
modelo = RegressaoLinearSimples()
modelo.ajustar(area, preco)
# Interpretar resultados
print(f"Intercepto: R$ {modelo.intercepto:.2f}k")
print(f"Por cada m² adicional, o preço aumenta R${modelo.coeficiente*1000:.0f}")
# Visualizar resultados
modelo.plotar_resultados(area, preco, "Preço vs Área da Casa")
# Fazer predição para casa nova
casa_nova = 95  # m²
preco_estimado = modelo.predizer(np.array([casa_nova]))[0]
print(f"Casa de {casa_nova}m²: R$ {preco_estimado:.0f}k")

# Dados: investimento em marketing (milhares) vs vendas (milhares)
investimento = np.array([10, 20, 30, 40, 50, 60, 70, 80])
vendas = np.array([100, 150, 200, 250, 300, 350, 400, 450])
modelo = RegressaoLinearSimples()
modelo.ajustar(investimento, vendas)
print(f"Para cada R$ 1.000 investidos em marketing:")
print(f"As vendas aumentam em R$ {modelo.coeficiente*1000:.0f}")

# Dados: temperatura (°C) vs vendas de sorvete (unidades)
temperatura = np.array([15, 18, 22, 25, 28, 30, 32, 35])
vendas_sorvete = np.array([20, 35, 50, 70, 85, 95, 110, 130])
modelo = RegressaoLinearSimples()
modelo.ajustar(temperatura, vendas_sorvete)
# Previsão para um dia quente
temp_prevista = 38
vendas_previstas = modelo.predizer(np.array([temp_prevista]))[0]
print(f"Com {temp_prevista}°C, espera-se vender {vendas_previstas:.0f} sorvetes")

# Dados: horas de estudo vs nota (0-10)
horas_estudo = np.array([1, 2, 3, 4, 5, 6, 7, 8])
nota = np.array([3.5, 4.2, 5.1, 6.0, 6.8, 7.5, 8.2, 8.9])
modelo = RegressaoLinearSimples()
modelo.ajustar(horas_estudo, nota)
metricas = modelo.calcular_metricas(horas_estudo, nota)
print(
    f"Cada hora adicional de estudo aumenta a nota em {modelo.coeficiente:.2f} pontos"
)
print(f"O modelo explica {metricas['R²']*100:.1f}% da variação nas notas")

y_pred = modelo.predizer(x)
residuos = y - y_pred
# Verificações importantes:
print(f"Média dos resíduos: {np.mean(residuos):.4f}")  # Deve ser ~0
print(f"Desvio padrão: {np.std(residuos):.4f}")
