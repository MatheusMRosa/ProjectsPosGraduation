import numpy as np
import matplotlib.pyplot as plt 
from typing import Tuple, Dict

class RegressaoLinearSimples:
    def __init__(self):
        self.intercepto = None # a
        self.coeficiente = None # b
        self.ajustado = False

    def calcular_coeficientes(self, x: np.ndarray, y: np.ndarray) -> Tuple[float,float]:
        # Médias
        x_media = np.mean(x)
        y_media = np.mean(y)
        # Numerador: Σ((x - x̄)(y - ȳ))
        numerador = np.sum((x - x_media) * (y - y_media))
        # Denominador: Σ((x - x̄)²)
        denominador = np.sum((x - x_media) ** 2)
        # Coeficiente angular (inclinação)
        coeficiente = numerador / denominador
        # Intercepto
        intercepto = y_media - coeficiente * x_media
        return intercepto, coeficiente

    def ajustar(self, x: np.ndarray, y: np.ndarray):
        self.intercepto, self.coeficiente = self.calcular_coeficientes(x, y)
        self.ajustado = True
        print(f"✅ Modelo ajustado!")
        print(f" Equação: y = {self.intercepto:.2f} + {self.coeficiente:.2f}x")

    def predizer(self, x: np.ndarray) -> np.ndarray:
        if not self.ajustado:
            raise ValueError("Modelo não foi ajustado. Execute ajustar() primeiro.")
        return self.intercepto + self.coeficiente * x

    def calcular_metricas(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        y_pred = self.predizer(x)
        # Erro Médio Quadrático (MSE)
        mse = np.mean((y - y_pred) ** 2)
        # Raiz do Erro Médio Quadrático (RMSE)
        rmse = np.sqrt(mse)
        # Erro Médio Absoluto (MAE)
        mae = np.mean(np.abs(y - y_pred))
        # Coeficiente de Determinação (R²)
        ss_res = np.sum((y - y_pred) ** 2) # Soma dos quadrados dos resíduos
        ss_tot = np.sum((y - np.mean(y)) ** 2) # Soma total dos quadrados
        r2 = 1 - (ss_res / ss_tot)
        return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2} 

    def plotar_resultados(self, area, preco, titulo):
        # Define o tamanho da figura
        plt.figure(figsize=(8, 5))
        
        # Plota os pontos reais (dispersão)
        plt.scatter(area, preco, color='blue', label='Dados Reais')
        
        # Se o seu modelo já tiver um método de previsão, você pode traçar a linha de tendência:
        plt.plot(area, self.predizer(area), color='red', label='Previsão do Modelo')
        
        # Configura título e rótulos dos eixos
        plt.title(titulo)
        plt.xlabel('Área (m²)')
        plt.ylabel('Preço (R$)')
        
        # Adiciona grade e legenda
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        
        # Exibe o gráfico
        plt.show()
