import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from umap import UMAP

np.random.seed(42)
n_per_species = 100

species_a = np.random.normal(loc=[38, 17, 190, 3700], scale=[2, 1, 5, 200], size=(n_per_species, 4))
species_b = np.random.normal(loc=[48, 18, 200, 4500], scale=[3, 1, 6, 300], size=(n_per_species, 4))
species_c = np.random.normal(loc=[47, 15, 215, 5200], scale=[2, 1, 7, 400], size=(n_per_species, 4))

X = np.vstack([species_a, species_b, species_c])
y = np.array(['Adelie']*100 + ['Chinstrap']*100 + ['Gentoo']*100)

#Standardize the Data
X_scaled = StandardScaler().fit_transform(X)

reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
embedding = reducer.fit_transform(X_scaled)

# Visualize the Results
plt.figure(figsize=(10, 7))
sns.scatterplot(
    x=embedding[:, 0], 
    y=embedding[:, 1], 
    hue=y, 
    palette='viridis', 
    s=60, 
    alpha=0.8
)

plt.title('UMAP Projection of Penguin Measurements', fontsize=15)
plt.xlabel('UMAP 1')
plt.ylabel('UMAP 2')
plt.legend(title='Species')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()