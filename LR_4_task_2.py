# Імпорт необхідних функцій та бібліотек для роботи з даними та графіками
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import pairwise_distances_argmin

# Завантажуємо набір даних Iris, вбудований у scikit-learn
iris = load_iris()
# Витягуємо масив ознак (довжина та ширина чашолистка і пелюстки)
X = iris['data']
# Витягуємо мітки справжніх класів (для порівняння, хоча для кластеризації вони не потрібні)
y = iris['target']

# Ініціалізуємо об'єкт KMeans для пошуку 3 кластерів (оскільки є 3 типи ірисів)
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, max_iter=300, random_state=42)

# Навчаємо модель KMeans на нашому наборі ознак X
kmeans.fit(X)

# Прогнозуємо кластери для кожного об'єкта в X
y_kmeans = kmeans.predict(X)

# Будуємо точковий графік, використовуючи перші дві ознаки, розфарбовані за передбаченими кластерами
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')

# Отримуємо координати знайдених центрів кластерів
centers = kmeans.cluster_centers_

# Наносимо центри кластерів на графік у вигляді великих напівпрозорих чорних точок
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5)
plt.title("Кластеризація k-середніх для набору даних Iris")
plt.show()

# Створюємо власну функцію для реалізації алгоритму k-середніх "вручну"
def find_clusters(X, n_clusters, rseed=2):
    # Ініціалізуємо генератор випадкових чисел для забезпечення відтворюваності
    rng = np.random.RandomState(rseed)
    # Вибираємо випадкові індекси для початкових центрів кластерів
    i = rng.permutation(X.shape[0])[:n_clusters]
    # Призначаємо випадкові точки як початкові центри
    centers = X[i]
    
    # Починаємо ітеративний процес, який триватиме до стабілізації центрів
    while True:
        # Знаходимо найближчий центр для кожної точки (призначаємо мітки кластерів)
        labels = pairwise_distances_argmin(X, centers)
        
        # Обчислюємо нові центри як математичне очікування (середнє) точок кожного кластеру
        new_centers = np.array([X[labels == i].mean(0) for i in range(n_clusters)])
        
        # Перевіряємо умову збіжності: якщо нові центри збігаються зі старими, алгоритм завершено
        if np.all(centers == new_centers):
            break
            
        # Якщо алгоритм не зійшовся, оновлюємо координати центрів для наступної ітерації
        centers = new_centers
        
    # Повертаємо остаточні центри та відповідні мітки
    return centers, labels

# Викликаємо нашу кастомну функцію для пошуку 3 кластерів
centers, labels = find_clusters(X, 3)

# Відображаємо результати нашої кастомної функції на графіку
plt.scatter(X[:, 0], X[:, 1], c=labels, s=50, cmap='viridis')
plt.title("Власна реалізація алгоритму k-середніх для набору даних Iris")
plt.show()