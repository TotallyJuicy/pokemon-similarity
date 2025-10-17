# pokemon_similarity.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------
# 1. Load and clean dataset
# ------------------------------
df = pd.read_csv("pokemon.csv")

# Keep only relevant columns
features = ['HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']
type_features = ['Type 1', 'Type 2']
name_col = 'Name'

# Fill missing Type 2 values
df['Type 2'] = df['Type 2'].fillna('None')

# One-hot encode types
df_encoded = pd.get_dummies(df[type_features])

# Combine stats + encoded types
X = pd.concat([df[features], df_encoded], axis=1)

# Normalize stats so they’re comparable
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# 2. Compute similarity
# ------------------------------
similarity_matrix = cosine_similarity(X_scaled)

# Map Pokémon names to row indices
name_to_index = {name: i for i, name in enumerate(df[name_col])}

# Function to get top N similar Pokémon
def get_top_similar_pokemon(pokemon_name, top_n=10):
    if pokemon_name not in name_to_index:
        print(f"{pokemon_name} not found in dataset.")
        return
    idx = name_to_index[pokemon_name]
    sims = list(enumerate(similarity_matrix[idx]))
    sims = sorted(sims, key=lambda x: x[1], reverse=True)
    top_matches = sims[1:top_n+1]  # skip self
    results = [(df.loc[i, name_col], sim) for i, sim in top_matches]
    return results

# ------------------------------
# 3. Run queries
# ------------------------------
queries = ["Pikachu", "Squirtle", "Charizard" , "Mewtwo"]

for q in queries:
    print(f"\nTop 10 most similar Pokémon to {q}:")
    results = get_top_similar_pokemon(q)
    for name, sim in results:
        print(f"{name:<15} Similarity: {sim:.3f}")
