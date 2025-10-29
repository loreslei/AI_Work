import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
import pandas as pd


data = np.loadtxt("../EMGsDataset.csv", delimiter=',')
data = data.T  

X_ = data[:, :-1]
y = data[:, -1:]  

N, p = X_.shape
X = np.hstack((np.ones((N, 1)), X_))

y = (y - 1).astype(int)
classes = np.unique(y)
C = len(classes)  

# Cria a matriz one-hot encoding
Y = np.zeros((N, C))
Y[np.arange(N), y.flatten()] = 1

R = 500 


accuracies_history = []


print(f"Iniciando simulação de Monte Carlo com {R} rodadas...")
for r in range(R):
    
    idx = np.random.permutation(N)
    Xr_ = X_[idx,:]
    Xr = X[idx, :]
    Yr = Y[idx, :]
    yr_labels = y[idx]

    
    split_idx = int(N * 0.8)
    X_treino, X_teste = Xr[:split_idx, :], Xr[split_idx:, :]
    X_treino_, X_teste_ = Xr_[:split_idx, :], Xr[split_idx:, :]
    Y_treino, Y_teste = Yr[:split_idx, :], Yr[split_idx:, :] 
    y_teste_labels = yr_labels[split_idx:]
    

    N_teste = X_teste.shape[0]
    Beta_hat = np.linalg.pinv(X_treino.T @ X_treino) @ X_treino.T @ Y_treino
    Y_pred_scores = X_teste @ Beta_hat
    y_pred_labels = np.argmax(Y_pred_scores, axis=1)
    correct_predictions = np.sum(y_pred_labels == y_teste_labels.flatten())
    accuracy = correct_predictions / N_teste
    accuracies_history.append(accuracy * 100)


# Resultados 
results = []
model_name = "MQO Tradicional"
results.append({
    "Acc. Média": f'{np.mean(accuracies_history):.4f}%',
    "Desvio Padrão": f'{np.std(accuracies_history):.4f}',
    "Acc. Mínima": f'{np.min(accuracies_history):.4f}%',
    "Acc. Máxima": f'{np.max(accuracies_history):.4f}%'
})


results_df = pd.DataFrame(results)



ROTULOS = ['Neutro', 'Sorriso', 'Sobrancelhas Levantadas', 'Surpreso', 'Rabugento']

COLORS = ['#ffa2a2', '#5ee9b5', '#8ec5ff', '#a684ff', '#fda5d5']

fig, axes = plt.subplots(1, 2, figsize=(17, 7), sharey=True)

# Dados de Testes
X_teste_ = X_teste[:, 1:] 
cores_reais = [COLORS[int(label)] for label in y_teste_labels.flatten()]
axes[0].scatter(X_teste_[:, 0], X_teste_[:, 1], c=cores_reais)
axes[0].set_title('Dados de Teste')
axes[0].set_xlabel('Corrugador do Supercílio')
axes[0].set_ylabel('Zigomático Maior')

# Fundo Fronteiras
x_min, x_max = X_[:, 0].min() - 1, X_[:, 0].max() + 1
y_min, y_max = X_[:, 1].min() - 1, X_[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                    np.linspace(y_min, y_max, 300))

grid_points = np.c_[xx.ravel(), yy.ravel()].T
grid_com_intercepto = np.hstack((np.ones((grid_points.shape[1], 1)), grid_points.T))
Z = np.argmax(grid_com_intercepto @ Beta_hat, axis=1)
Z = np.array(Z).reshape(xx.shape)

cores_fundo = ListedColormap(COLORS)  
boundaries = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
norm = BoundaryNorm(boundaries, cores_fundo.N, clip=True)

axes[1].contourf(xx, yy, Z, alpha=0.25, cmap=cores_fundo, norm=norm)

# Fim das fronteiras
cores_preditas = [COLORS[int(label)] for label in y_pred_labels]

axes[1].scatter(X_teste_[:, 0], X_teste_[:, 1], c=cores_preditas)

model_name = "MQO Tradicional"
axes[1].set_title(f'Predição com {model_name}')

pd.options.display.float_format = '{:.6f}'.format
table_text = results_df.to_string(index=False)
full_text = f"Resultados da Validação por Monte Carlo ({R} rodadas)\n" + "="*90 + f"\n{table_text}"


plt.tight_layout(rect=[0, 0.35, 1, 1])

plt.figtext(0.5, 0.3, full_text, ha='center', va='top', fontsize=11, family='monospace',
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "alpha": 0.5})


#Legendinha no final canto inferior esquerdo

legend_patches = [mpatches.Patch(color=COLORS[i], label=ROTULOS[i]) for i in range(len(ROTULOS))]


fig.legend(handles=legend_patches, 
           loc='lower right', 
           bbox_to_anchor=(0.20, 0.15),
           ncols=1, 
           fontsize='medium',
           title='Legenda',
           frameon=False)

plt.show()