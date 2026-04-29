import json
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn import covariance, cluster
from sklearn.decomposition import PCA

# Вхідний файл із символічними позначеннями компаній
input_file = 'company_symbol_mapping.json'

# Завантаження прив'язок символів компаній до їх повних назв
with open(input_file, 'r', encoding='utf-8') as f:
    company_symbols_map = json.loads(f.read())

# Отримуємо список символів для завантаження
symbols = list(company_symbols_map.keys())

print("Завантаження даних з Yahoo Finance... (це може зайняти кілька секунд)")
# Завантаження архівних даних котирувань через yfinance
data = yf.download(symbols, start="2003-07-03", end="2007-05-04", progress=False)

# Вилучення котирувань відкриття та закриття
open_prices = data['Open'].dropna(axis=1)
close_prices = data['Close'].dropna(axis=1)

# Оновлюємо список валідних символів та їх назв після фільтрації
valid_symbols = open_prices.columns.tolist()
# Масив з ПОВНИМИ назвами компаній
valid_names = np.array([company_symbols_map[sym] for sym in valid_symbols])

# Обчислення різниці між котируваннями при закритті та відкритті біржі
quotes_diff = (close_prices - open_prices).values

# Нормалізуємо дані
X = quotes_diff.copy()
X /= X.std(axis=0)

print("Створення моделі графа та навчання...")
edge_model = covariance.GraphicalLassoCV()

with np.errstate(invalid='ignore'):
    edge_model.fit(X)

print("Кластеризація на основі поширення подібності...")
_, labels = cluster.affinity_propagation(edge_model.covariance_)
num_labels = labels.max()

# Виведення результатів у консоль
print("\n--- Результати кластеризації (підгрупи на фондовому ринку) ---")
for i in range(num_labels + 1):
    cluster_names = valid_names[labels == i]
    if len(cluster_names) > 0:
        print(f"Кластер {i+1} ==> {', '.join(cluster_names)}")

print("\nПобудова графіка...")

# Зменшуємо розмірність даних компаній (X.T) до 2 осей (2D) для візуалізації
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X.T)

# Налаштування розміру графіка (ще трохи збільшено для довгих назв)
plt.figure(figsize=(15, 10))

# Створюємо масив кольорів для кластерів
unique_labels = set(labels)
colors = plt.get_cmap('tab10', len(unique_labels))

# Малюємо точки для кожного кластера
for k in unique_labels:
    class_members = labels == k
    plt.scatter(X_2d[class_members, 0], X_2d[class_members, 1], 
                c=[colors(k)], s=150, alpha=0.8, edgecolors='k', label=f'Кластер {k+1}')

# Додаємо текстові підписи (ПОВНІ НАЗВИ КОМПАНІЙ) біля кожної точки
# Змінено valid_symbols на valid_names
for i, name in enumerate(valid_names):
    plt.annotate(name, (X_2d[i, 0], X_2d[i, 1]), 
                 xytext=(10, 10), textcoords='offset points', fontsize=11, fontweight='bold')

plt.title('Візуалізація підгруп на фондовому ринку (Метод PCA)', fontsize=16)
plt.xlabel('Головна компонента 1 (Стиснені дані)', fontsize=12)
plt.ylabel('Головна компонента 2 (Стиснені дані)', fontsize=12)
plt.legend(loc='best', title='Кластери')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# Відображення графіка
plt.show()