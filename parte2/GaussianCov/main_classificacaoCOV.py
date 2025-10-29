import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

from GaussianClassifierCov import GaussianClassifierCov

data = np.loadtxt("../EMGsDataset.csv", delimiter=',')
X, y = data[:-1, :], data[-1:, :]

R = 500
accuracies = [] 

print(f"Iniciando a simulação de Monte Carlo com R = {R} rodadas...")

for r in range(R):
   
    num_samples = X.shape[1]
    shuffled_indices = np.random.permutation(num_samples)
    train_size = int(0.8 * num_samples)
    train_indices = shuffled_indices[:train_size]
    test_indices = shuffled_indices[train_size:]

    X_treino, y_treino = X[:, train_indices], y[:, train_indices]
    x_teste, y_teste = X[:, test_indices], y[:, test_indices]
    N_teste = x_teste.shape[1]

    gcv = GaussianClassifierCov(X_treino, y_treino)
    gcv.fit()
    y_predicoes = [gcv.predict(x_teste[:, [j]]) for j in range(N_teste)]
    correct_predictions = np.sum(np.array(y_predicoes) == y_teste.flatten())
    accuracies.append((correct_predictions / N_teste) * 100)

results_data = [[
    'Cov. de todo cj. treino',
    f'{np.mean(accuracies):.2f}%',
    f'{np.std(accuracies):.4f}',
    f'{np.max(accuracies):.2f}%',
    f'{np.min(accuracies):.2f}%'
]]
headers = ["Classificador", "Acc. Média", "Desvio Padrão", "Acc. Máxima", "Acc. Mínima"]
df_results = pd.DataFrame(results_data, columns=headers)

# --- Seção de Plotagem ---
ROTULOS = ['Neutro', 'Sorriso', 'Sobrancelhas Levantadas', 'Surpreso', 'Rabugento']
COLORS = ['#ffa2a2', '#5ee9b5', '#8ec5ff', '#a684ff', '#fda5d5']

fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True, sharex=True)

# Plot dados teste
y_flat_teste = y_teste.flatten()
cores_plotagem_teste = [COLORS[int(label) - 1] for label in y_flat_teste]
axes[0].scatter(x_teste[0, :], x_teste[1, :], c=cores_plotagem_teste, marker='.')
axes[0].set_title('Dados de Teste (Real)')
axes[0].set_xlabel('Corrugador do Supercílio')
axes[0].set_ylabel('Zigomático Maior')
axes[0].set_aspect('equal', adjustable='box')

# Plot predicao
ax_gcv = axes[1]
clf_plot = GaussianClassifierCov(X_treino, y_treino)
clf_plot.fit()

# Grade para fronteiras de decisão
x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid_points = np.c_[xx.ravel(), yy.ravel()].T

# Gera as predições para a grade
Z = np.array([clf_plot.predict(grid_points[:, [j]]) for j in range(grid_points.shape[1])]).reshape(xx.shape) - 1

# Desenha as fronteiras e as predições
cores_fundo = ListedColormap(COLORS)
boundaries = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
norm = BoundaryNorm(boundaries, cores_fundo.N, clip=True)
ax_gcv.contourf(xx, yy, Z, alpha=0.25, cmap=cores_fundo, norm=norm)

y_pred_plot = [clf_plot.predict(x_teste[:, [j]]) for j in range(N_teste)]
cores_pred = [COLORS[int(label) - 1] for label in y_pred_plot]
ax_gcv.scatter(x_teste[0, :], x_teste[1, :], c=cores_pred, marker='.')
ax_gcv.set_title(f'Cov. de todo cj. treino')
ax_gcv.set_aspect('equal', adjustable='box')

# Tabela com resultados
table_text = df_results.to_string(index=False)
full_text = f"Resultados da Validação por Monte Carlo ({R} rodadas)\n" + "="*70 + f"\n{table_text}"
plt.tight_layout(rect=[0, 0.35, 1, 1])
plt.figtext(0.5, 0.25, full_text, ha='center', va='top', fontsize=10, family='monospace',
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "alpha": 0.5})

# Legenda
legend_patches = [mpatches.Patch(color=COLORS[i], label=ROTULOS[i]) for i in range(len(ROTULOS))]
fig.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, 0.0),
           ncols=len(ROTULOS), fontsize='medium', title='Legenda', frameon=False)

plt.show()