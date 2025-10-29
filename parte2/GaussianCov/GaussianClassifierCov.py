import numpy as np

class GaussianClassifierCov:
    """
    Classificador Gaussiano Cov. de todo cj. treino

    Este classificador assume que todas as classes compartilham a mesma matriz de 
    covariância, que é calculada a partir de todo o conjunto de treinamento.
    A classificação é baseada na minimização da distância de Mahalanobis.
    """
    def __init__(self, X_train, y_train):
        self.classes = np.unique(y_train)
        self.C = len(self.classes)
        self.p, self.N = X_train.shape
        self.X_train_full = X_train
        y_train_flat = y_train.flatten()
        self.X_by_class = [X_train[:, y_train_flat == i] for i in self.classes]
        self.mu = [None] * self.C     
        self.Sigma_inv = None         # A inversa da matriz de covariância única

    def fit(self):
        for i in range(self.C):
            self.mu[i] = np.mean(self.X_by_class[i], axis=1).reshape(self.p, 1)
        # 2. Calcula uma única matriz de covariância com todos os dados de treino
        Sigma = np.cov(self.X_train_full)
        self.Sigma_inv = np.linalg.pinv(Sigma) 

    def predict(self, X_teste):
        scores = []
        
        for i in range(self.C):
            # Calcula a distância de Mahalanobis ao quadrado
            mahalanobis_dist = (X_teste - self.mu[i]).T @ self.Sigma_inv @ (X_teste - self.mu[i])
            scores.append(mahalanobis_dist.item())
            
        
        classe_predita = np.argmin(scores)
        
        
        return self.classes[classe_predita]