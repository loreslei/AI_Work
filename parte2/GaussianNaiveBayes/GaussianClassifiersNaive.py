import numpy as np

class GaussianClassifierNaive:
    def __init__(self,X_train, y_train):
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
         
    
    def fit(self):

        Sigma_agregada = np.cov(self.x_train_full)
        for i in range(self.C):

            self.mu[i] = np.mean(self.X[i],axis=1).reshape(self.p,1)
            self.Py[i] = self.n[i]/self.N
            
            self.Sigma[i] = np.diag(np.diag(Sigma_agregada))
            self.Sigma_det[i] = np.linalg.det(self.Sigma[i])
            self.Sigma_inv[i] = np.linalg.pinv(self.Sigma[i])

    def predict(self, X_teste):
        distancias_mahalanobis = []
        # epsilon = 1e-10 
        
        for i in range(self.C):

            mahalanobis_q = (X_teste - self.mu[i]).T @ self.Sigma_inv[i] @ (X_teste - self.mu[i])     
            """ score =  + (1/2)*np.log(self.Sigma_det[i] + epsilon) + (1/2)*mahalanobis_q[0,0]
            scores_ponto_atual.append(score) """
            distancias_mahalanobis.append(mahalanobis_q[0, 0])
            
        classe_predita = np.argmin(distancias_mahalanobis)  # scores_ponto_atual 
        
        return classe_predita + 1
        
        
