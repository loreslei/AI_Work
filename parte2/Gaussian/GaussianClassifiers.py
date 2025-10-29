import numpy as np

class GaussianClassifier:
    def __init__(self,X_train, y_train, lmb):
        self.classes = np.unique(y_train)
        self.C = len(self.classes)
        self.p, self.N = X_train.shape
        y_train_flat = y_train.flatten()
        self.X =  [X_train[:,y_train_flat==i] for i in self.classes]
        self.n =  [Xi.shape[1] for Xi in self.X] # qtd de amostras em cada classe
        self.Sigma = [None]*self.C
        self.mu = [None]*self.C
        self.Sigma_inv = [None]*self.C
        self.Sigma_det = [None]*self.C
        self.Py = [None]*self.C #probabilidade a priori
        self.predicao = [None]*self.C
        self.x_train_full = X_train
        self.lmb = lmb
        
        
    
    def fit(self):

        Sigma_agregada = np.cov(self.x_train_full)
        for i in range(self.C):

            self.mu[i] = np.mean(self.X[i],axis=1).reshape(self.p,1)
            self.Py[i] = self.n[i]/self.N
            
            if self.lmb == 0:
                self.Sigma[i] = np.cov(self.X[i]) # matriz de covariancia
            elif self.lmb == 1:
                self.Sigma[i] = Sigma_agregada  #matriz de covariancia agregada
            
            else:
                numerador = (1 - self.lmb) * self.n[i] * np.cov(self.X[i]) + (self.lmb * self.N * Sigma_agregada)
                denominador = (1 - self.lmb) * self.n[i] + (self.lmb * self.N)

                self.Sigma[i] = numerador / denominador       
    
            self.Sigma_det[i] = np.linalg.det(self.Sigma[i])
            self.Sigma_inv[i] = np.linalg.pinv(self.Sigma[i])

    def predict(self, X_teste):
        scores_ponto_atual = []
        epsilon = 1e-10 
        
        for i in range(self.C):

            mahalanobis_q = (X_teste - self.mu[i]).T @ self.Sigma_inv[i] @ (X_teste - self.mu[i])                
            score = np.log(self.Py[i] + epsilon) - (1/2)*np.log(self.Sigma_det[i] + epsilon) - (1/2)*mahalanobis_q[0,0]
            scores_ponto_atual.append(score)
            
        classe_predita = np.argmax(scores_ponto_atual)    
        
        return classe_predita + 1
        
        
