import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import pandas as pd
import csv
from GaussianClassifiersNaive import GaussianClassifierNaive


data = np.loadtxt("../EMGsDataset.csv", delimiter=',')
X, y = data[:-1,:], data[-1:,:]

ROTULOS = ['Neutro', 'Sorriso', 'Sobrancelhas Levantadas', 'Surpreso', 'Rabugento']

COLORS = ['#ffa2a2', '#5ee9b5', '#8ec5ff', '#a684ff', '#fda5d5']


R = 500

accuracies_list = []

print(f"Iniciando simulação de Monte Carlo com {R} rodadas...")

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True, sharex=True)


for r in range(R):
    
    num_samples = X.shape[1]
    shuffled_indices = np.random.permutation(num_samples)
    train_size = int(0.8 * num_samples)
    train_indices = shuffled_indices[:train_size]
    test_indices = shuffled_indices[train_size:]

    X_treino, y_treino = X[:, train_indices], y[:, train_indices]
    x_teste, y_teste = X[:, test_indices], y[:, test_indices]

    # Treina o modelo
    gc = GaussianClassifierNaive(X_treino, y_treino)
    gc.fit()

    # Realiza as predições 
    N_teste = x_teste.shape[1]
    y_predicoes = [gc.predict(x_teste[:, [j]]) for j in range(N_teste)]

    # desempenho
    correct_predictions = np.sum(np.array(y_predicoes) == y_teste.flatten())
    accuracy = (correct_predictions / N_teste)*100
    accuracies_list.append(accuracy)

# Fundo Fronteiras
x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                    np.linspace(y_min, y_max, 300))

grid_points = np.c_[xx.ravel(), yy.ravel()].T
Z = [gc.predict(grid_points[:, [j]]) for j in range(grid_points.shape[1])]
Z = np.array(Z).reshape(xx.shape)
Z -= 1

cores_fundo = ListedColormap(COLORS)  
boundaries = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
norm = BoundaryNorm(boundaries, cores_fundo.N, clip=True)

axes[1].contourf(xx, yy, Z, alpha=0.25, cmap=cores_fundo, norm=norm)

# Fim das fronteiras

results = []
results.append({
    "Modelo": "Gaussian Naive Bayes",
    "Acc. Média": f'{np.mean(accuracies_list):.2f}%',
    "Desvio Padrão": f'{np.std(accuracies_list):.4f}',
    "Acc. Mínima": f'{np.min(accuracies_list):.2f}%',
    "Acc. Máxima": f'{np.max(accuracies_list):.2f}%'
})
results_df = pd.DataFrame(results)



# Gráfico 1: Dados originais completos
y_flat = y.flatten()

cores_plotagem = [COLORS[int(label) - 1] for label in y_flat]
axes[0].scatter(X[0, :], X[1, :], c=cores_plotagem, marker='.')
axes[0].set_title('Dados de Teste')
axes[0].set_xlabel('Corrugador do Supercílio')
axes[0].set_ylabel('Zigomático Maior')
axes[0].set_aspect('equal', adjustable='box')

# Gráfico 2: Predição do modelo (usando a última rodada da simulação)
cores_preditas = [COLORS[int(label) - 1] for label in y_predicoes]
axes[1].scatter(x_teste[0, :], x_teste[1, :], c=cores_preditas, marker='.')
axes[1].set_title('Predição Naive Bayes')
axes[1].set_aspect('equal', adjustable='box')

table_text = results_df.to_string(index=False)
full_text = f"Resultados da Validação por Monte Carlo ({R} rodadas)\n" + "="*90 + f"\n{table_text}"

plt.tight_layout(rect=[0, 0.35, 1, 1])

plt.figtext(0.5, 0.3, full_text, ha='center', va='top', fontsize=11, family='monospace',
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "alpha": 0.5})


plt.show()