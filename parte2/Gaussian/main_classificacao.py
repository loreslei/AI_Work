import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
from GaussianClassifiers import GaussianClassifier


data = np.loadtxt("../EMGsDataset.csv", delimiter=',')
X, y = data[:-1, :], data[-1:, :]

# adicionamos o 1e-10 para fins de teste
LAMBDAS = [0, 1e-10, 0.25, 0.5, 0.75, 1]

R = 500

accuracies = {lmb: [] for lmb in LAMBDAS}

print(f"Iniciando a simulação de Monte Carlo com R = {R} rodadas...")

for r in range(R):
    if (r + 1) % 50 == 0:
        print(f"  Processando rodada {r + 1}/{R}...")

    num_samples = X.shape[1]
    shuffled_indices = np.random.permutation(num_samples)
    train_size = int(0.8 * num_samples)
    train_indices = shuffled_indices[:train_size]
    test_indices = shuffled_indices[train_size:]

    X_treino, y_treino = X[:, train_indices], y[:, train_indices]
    x_teste, y_teste = X[:, test_indices], y[:, test_indices]

    for lmb in LAMBDAS:
        gc = GaussianClassifier(X_treino, y_treino, lmb)
        gc.fit()

        N_teste = x_teste.shape[1]
        y_predicoes = [gc.predict(x_teste[:, [j]]) for j in range(N_teste)]
        
        y_predicoes_ajustadas = np.array(y_predicoes) 
        
        correct_predictions = np.sum(y_predicoes_ajustadas == y_teste.flatten())
        accuracy = correct_predictions / N_teste
        accuracies[lmb].append(accuracy * 100)

results_data = []
for lmb in LAMBDAS:
    acc_list = accuracies[lmb]
    results_data.append([
        f'{lmb}',
        f'{np.mean(acc_list):.2f}%',
        f'{np.std(acc_list):.4f}',
        f'{np.max(acc_list):.2f}%',
        f'{np.min(acc_list):.2f}%'
    ])

headers = ["λ (Lambda)", "Acc. Média", "Desvio Padrão", "Acc. Máxima", "Acc. Mínima"]
df_results = pd.DataFrame(results_data, columns=headers)


ROTULOS = ['Neutro', 'Sorriso', 'Sobrancelhas Levantadas', 'Surpreso', 'Rabugento']

COLORS = ['#ffa2a2', '#5ee9b5', '#8ec5ff', '#a684ff', '#fda5d5']


# Plot 1: Dados originais

fig, axis = plt.subplots(1, 1)
y_flat = y.flatten()
cores_plotagem_total = [COLORS[int(label) - 1] for label in y_flat]
axis.scatter(X[0, :], X[1, :], c=cores_plotagem_total, marker='.')
axis.set_title('Dados Originais')
axis.set_xlabel('Corrugador do Supercílio')
axis.set_ylabel('Zigomático Maior')

legend_patches = [mpatches.Patch(color=COLORS[i], label=ROTULOS[i]) for i in range(len(ROTULOS))]

fig.legend(handles=legend_patches, 
           ncols=1,
           bbox_to_anchor=(0.9, 0.88), 
           fontsize='medium',
           title='Legenda')

fig, axes = plt.subplots(1, len(LAMBDAS) + 1, figsize=(17, 7), sharey=True, sharex=True)

# Plot 2: Dados de teste
y_flat = y_teste.flatten()
cores_plotagem_total = [COLORS[int(label) - 1] for label in y_flat]
axes[0].scatter(x_teste[0, :], x_teste[1, :], c=cores_plotagem_total, marker='.')
axes[0].set_title('Dados de Teste')

axes[0].set_xlabel('Corrugador do Supercílio')
axes[0].set_ylabel('Zigomático Maior')

axes[0].set_aspect('equal', adjustable='box')


for i, lmb in enumerate(LAMBDAS):
    ax = axes[i + 1]
    mean_accuracy = np.mean(accuracies[lmb])

    gc = GaussianClassifier(X_treino, y_treino, lmb)
    gc.fit()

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
    
    ax.contourf(xx, yy, Z, alpha=0.25, cmap=cores_fundo, norm=norm)

    # Fim das fronteiras
    
    N_teste = x_teste.shape[1]
    y_predicoes = [gc.predict(x_teste[:, [j]]) for j in range(N_teste)]
    cores_preditas = [COLORS[int(label)-1] for label in y_predicoes]

    ax.scatter(x_teste[0, :], x_teste[1, :], c=cores_preditas, marker='.')
    ax.set_title(f'Predição com λ = {lmb}')
    ax.set_aspect('equal', adjustable='box')

# tabela com acurácia

table_text = df_results.to_string(index=False)

full_text = f"Resultados da Validação por Monte Carlo ({R} rodadas)\n" + "="*75 + f"\n{table_text}"

plt.tight_layout(rect=[0, 0.35, 1, 1])


plt.figtext(0.5, 0.3, full_text, ha='center', va='top', fontsize=10, family='monospace',
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "alpha": 0.5})

#Legendinha no final canto inferior esquerdo

legend_patches = [mpatches.Patch(color=COLORS[i], label=ROTULOS[i]) for i in range(len(ROTULOS))]


fig.legend(handles=legend_patches, 
           loc='lower right', 
           bbox_to_anchor=(0.22, 0.1),
           ncols=1, 
           fontsize='medium',
           title='Legenda',
           frameon=False)


plt.show()