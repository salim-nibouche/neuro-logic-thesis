
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics.pairwise import euclidean_distances

class ClusterMetric:
    
    def __init__(self, X):
        
        self.X = X
    
    def davies_bouldin_score(self, clusters):
        return - davies_bouldin_score(self.X, clusters)
    
    def calinski_harabasz_score(self, clusters):
        return calinski_harabasz_score(self.X, clusters)
    
    def sil_l1(self, clusters):
        
        return silhouette_score(self.X, clusters, metric='l1')
    
    def sil_l2(self, clusters):
        return silhouette_score(self.X, clusters, metric='euclidean')
        
    def sil_cosine(self, clusters):
        
        return silhouette_score(self.X, clusters, metric='cosine')
    
    def sil_kernel(self, clusters, activation = 'sigmoid'):
        
        if not hasattr(self, 'kernel'):
            self.kernel = (self.X > 0).astype('float32') @ (self.X.T > 0).astype('float32') / self.X.shape[1]
            self.kernel /= np.linalg.norm(self.kernel)/np.sqrt(np.prod(self.kernel.shape))
            #self.kernel *= 100
        
        if activation == 'sigmoid':
            dist = 1 + np.tanh(-self.kernel)
        
        elif activation == 'exp':
            dist = np.exp(-self.kernel)
        
        else:
            raise NotImplementedError
        
        dist[np.arange(len(dist)),np.arange(len(dist))] = 0
        
        return silhouette_score(dist, clusters, metric = 'precomputed')
    
    def sil(self, clusters):
        
        return (self.sil_l2(clusters), self.sil_cosine(clusters), 
                self.sil_kernel(clusters), self.sil_kernel(clusters, activation='exp'))
    


