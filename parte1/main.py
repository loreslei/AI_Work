import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import pinv
import pandas as pd

# Função de predição
def predicao(X, beta):
    return X @ beta

data = np.loadtxt("aerogerador.dat", delimiter='\t') 


COLORS = ['#f6cfff', '#b8e6fe', '#c4b4ff', '#fccee8', '#96f7e4', '#a4f4cf', '#fef3c6', '#ffccd3']

BORDERS = ['#ed6aff', '#2b7fff', '#8e51ff', '#fb64b6', '#46ecd5', '#00d492', '#ffd230', '#ff2056']

#Dados sem a coluna de 1s (X_)
X_ = data[:, :-1]
y = data[:, -1:]
N, p = X_.shape

# Adiciona a coluna de 1s para o intercepto
X = np.hstack((
    np.ones((N, 1)), X_
))
rodadas = 500
lambdas = [0,0.25, 0.5, 0.75, 1.0]

rss_media_lista = []
rss_mqo_lista = []
rss_Tikhonov_map = {l: [] for l in lambdas}

for r in range(rodadas):
   
    idx = np.random.permutation(N)
    Xr_ = X_[idx,:] 
    Xr = X[idx, :]
    yr = y[idx, :]

    # Particionamento do conjunto de dados (80% treino, 20% teste)
    X_treino_ = Xr_[:int(N*.8),:]
    X_treino = Xr[:int(N*.8), :]
    y_treino = yr[:int(N*.8), :]
    
    X_teste_ = Xr_[int(N*.8):,:]
    X_teste = Xr[int(N*.8):, :] 
    y_teste = yr[int(N*.8):, :]
   

    # 1. Modelo baseado na Média
    beta_hat_media = np.array([
        [np.mean(y_treino)],
        [0]])
    
    #Predição
    y_pred_media = predicao(X_teste, beta_hat_media)
    #Medida de desempenho
    rss_media = np.sum((y_teste - y_pred_media)**2)
    rss_media_lista.append(rss_media)

    # 2. Modelo MQO Tradicional
    beta_hat_mqo = np.linalg.pinv(X_treino.T@X_treino)@X_treino.T@y_treino
    #Predição
    y_pred_mqo = predicao(X_teste, beta_hat_mqo)
    #Medida de desempenho
    rss_mqo = np.sum((y_teste - y_pred_mqo)**2)
    rss_mqo_lista.append(rss_mqo)
    
    # 3. Modelo MQO Regularizado (Tikhonov)
    I = np.identity(p + 1)
    y_pred_Tikhonov = {}
    for l in lambdas:
        
        beta_hat_Tikhonov = np.linalg.pinv(X_treino.T @ X_treino + l * I) @ X_treino.T @ y_treino
        y_pred_Tikhonov[l] = predicao(X_teste, beta_hat_Tikhonov)
        rss_Tikhonov = np.sum((y_teste - y_pred_Tikhonov[l])**2)
        rss_Tikhonov_map[l].append(rss_Tikhonov)
    
#Resultados
print("\n--- Resultados Finais da Simulação de Monte Carlo (500 rodadas) ---")
print("Métrica de Desempenho: RSS (Soma dos Desvios Quadráticos)\n")


resultados_rss = {
    "Modelo baseado na Média  ": rss_media_lista,
    "MQO tradicional          ": rss_mqo_lista,
    "MQO regularizado (λ=0)   ": rss_Tikhonov_map[0],
    "MQO regularizado (λ=0.25)": rss_Tikhonov_map[0.25],
    "MQO regularizado (λ=0.50)": rss_Tikhonov_map[0.50],
    "MQO regularizado (λ=0.75)": rss_Tikhonov_map[0.75],
    "MQO regularizado (λ=1.00)": rss_Tikhonov_map[1.00],
}

results_list = []
for nome, lista_rss in resultados_rss.items():
    results_list.append({
        "Modelo": nome,
        "Média RSS": np.mean(lista_rss),
        "Desvio Padrão": np.std(lista_rss),
        "Maior Valor": np.max(lista_rss),
        "Menor Valor": np.min(lista_rss)
    })
results_df = pd.DataFrame(results_list)

x_min = X_teste_[:, 0].min()
x_max = X_teste_[:, 0].max()
x_reta = np.linspace(x_min, x_max, 100).reshape(-1, 1)

# Este novo eixo X também precisa da coluna de 1s para o cálculo do intercepto.
X_reta_plot = np.hstack((
    np.ones((x_reta.shape[0], 1)), x_reta
))

fig_all = plt.figure(figsize=(10, 7)) 
ax = fig_all.add_subplot(111)
ax.scatter(data[:, 0], data[:, 1], c='#f4a8ff', alpha=0.6)
ax.set_title("Todo o conjunto de dados.", fontsize=16)
ax.set_xlabel("Velocidade do vento")
ax.set_ylabel("Potência gerada pelo aerogerador")

# Plotar
fig, axes = plt.subplots(1, 8, figsize=(28, 8), sharey=True, sharex=True)
fig.suptitle("Comparação dos Modelos de Regressão", fontsize=16)


# Subplot 0: Dados de teste
axes[0].scatter(X_teste_[:, 0], y_teste, color=COLORS[0])
y_reta_mqo = predicao(X_reta_plot, beta_hat_mqo)
y_reta_media = predicao(X_reta_plot, beta_hat_media)
axes[0].plot(x_reta, y_reta_mqo, color=BORDERS[2], linewidth=2) 
axes[0].plot(x_reta, y_reta_media, color=BORDERS[0], linewidth=2) # MUDANÇA: plot() para a reta
axes[0].set_title("Dados de Teste")
axes[0].set_xlabel("Vento (m/s)")
axes[0].set_ylabel("Potência (kW)")
axes[0].grid(True, linestyle='--', alpha=0.6)

# Subplot 1: Predições do Modelo da Média
y_reta_media = predicao(X_reta_plot, beta_hat_media)
axes[1].scatter(X_teste_[:, 0], y_pred_media, color=COLORS[1])
axes[1].plot(x_reta, y_reta_media, color=BORDERS[1], linewidth=2) # MUDANÇA: plot() para a reta
axes[1].set_title("Modelo da Média")
axes[1].set_xlabel("Vento (m/s)")
axes[1].grid(True, linestyle='--', alpha=0.6)


# Subplot 2: Predições do Modelo MQO
y_reta_mqo = predicao(X_reta_plot, beta_hat_mqo)
axes[2].plot(x_reta, y_reta_mqo, color=BORDERS[2], linewidth=2) 
axes[2].scatter(X_teste_[:, 0], y_pred_mqo, color=COLORS[2])
axes[2].set_title("MQO Tradicional")
axes[2].set_xlabel("Vento (m/s)")
axes[2].grid(True, linestyle='--', alpha=0.6)

# Subplots 3 a 6: Predições dos Modelos Tikhonov
for i, l in enumerate(lambdas):
    ax = axes[i + 3]
    beta_hat_tikhonov_final = np.linalg.pinv(X_treino.T @ X_treino + l * I) @ X_treino.T @ y_treino
    y_reta_tikhonov = predicao(X_reta_plot, beta_hat_tikhonov_final)
    ax.plot(x_reta, y_reta_tikhonov, color=BORDERS[i+3], linewidth=2)
    ax.scatter(X_teste_[:, 0], y_pred_Tikhonov[l], color=COLORS[i+3])
    ax.set_title(f"Tikhonov (λ={l})")
    ax.set_xlabel("Vento (m/s)")
    ax.grid(True, linestyle='--', alpha=0.6)

# --- 5. Adição da Tabela de Resultados à Figura ---

pd.options.display.float_format = '{:,.2f}'.format
table_text = results_df.to_string(index=False)
full_text = f"Resultados da Simulação de Monte Carlo ({rodadas} rodadas)\nMétrica de Desempenho: RSS (Soma dos Desvios Quadráticos)\n" + "="*110 + f"\n{table_text}"

plt.tight_layout(rect=[0, 0.5, 1, 0.93])

plt.figtext(0.5, 0.35, full_text, ha='center', va='top', fontsize=10, family='monospace',
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "alpha": 0.5})


plt.show()
