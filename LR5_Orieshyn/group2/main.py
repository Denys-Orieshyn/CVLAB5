# ----------- Кластеризація множини знімків поверхні Землі (ЛР №5, група вимог 2) -----------------

'''
Функціонал (ЛР №5, група вимог 2):
кластеризація 16 знімків ДЗЗ (Google Maps, супутниковий шар, однаковий масштаб) навчанням без вчителя.
Категорії: посівні території (field), ліси (forest), забудова (urban), водойми (water) - по 4 знімки.
Категорія з назви файлу не використовується кластеризацією, лише для перевірки результату.

Етапи:
1. Дескриптор знімка - ознаки згорткової мережі VGG16 (ImageNet, без класифікаційних шарів).
   Порівнюються два варіанти:
   - початковий - уся карта ознак 7x7x512 = 25088 значень (залежить від того, де на знімку розташовані об'єкти);
   - основний - карта ознак усереднюється по площі (pooling='avg', 512 значень) та нормується L2
     (після нормування евклідова відстань виражається через косинусну подібність - знімки порівнюються
     за напрямком вектора ознак, вплив загальної яскравості та контрасту зменшується).
2. Вибір K за метриками без розмітки: силует (max), Калінський-Харабаш (max), Девіс-Боулдін (min);
   підсумкове K - округлене середнє оцінок трьох метрик.
3. Кластеризація k-means (K = 4) - копії знімків із номером кластера в results/clusters/.
4. Ієрархічна кластеризація: дендрограма та AgglomerativeClustering.
5. Перевірка з категоріями з назв файлів: чистота кластерів та ARI.

Запуск:
    python main.py           - таблиці в консоль, результати в results/, показ дендрограми;
    python main.py --no-show - без показу вікон.
При першому запуску Keras завантажує ваги VGG16 (~58 МБ).

Package            Version
------------------ -----------
keras              3.11.3
matplotlib         3.11.2
numpy              1.26.4
scikit-learn       1.9.1
scipy              1.17.1
tensorflow         2.20.0
'''

import glob
import os
import shutil
import sys
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # приховати службові повідомлення TensorFlow

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

if '--no-show' in sys.argv:
    matplotlib.use('Agg')
import keras.utils as image  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from keras.applications.vgg16 import VGG16, preprocess_input  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from sklearn.cluster import AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,  # noqa: E402
                             silhouette_score)
from sklearn.preprocessing import normalize  # noqa: E402

warnings.filterwarnings('ignore')

DIR = os.path.dirname(os.path.abspath(__file__))
imdir = os.path.join(DIR, 'data')
targetdir = os.path.join(DIR, 'results', 'clusters') + os.sep
number_clusters = 4


# ===================== Ознаки знімків мережею VGG16 =====================
def vgg16_features(imdir, pooling=None):

    image.LOAD_TRUNCATED_IMAGES = True
    model = VGG16(weights='imagenet', include_top=False, pooling=pooling)   # pooling='avg' - усереднення по площі

    # Loop over files and get features
    filelist = glob.glob(os.path.join(imdir, '*.jpg'))
    filelist.sort()
    featurelist = []
    for i, imagepath in enumerate(filelist):
        print("    Status: %s / %s" % (i, len(filelist)), end="\r")
        img = image.load_img(imagepath, target_size=(224, 224))
        img_data = image.img_to_array(img)
        img_data = np.expand_dims(img_data, axis=0)
        img_data = preprocess_input(img_data)
        features = np.array(model.predict(img_data, verbose=0))
        featurelist.append(features.flatten())

    return filelist, np.array(featurelist)


# ===================== Кластеризація k-means та копіювання знімків за кластерами =====================
def clustering_without_a_teacher(filelist, featurelist, targetdir, number_clusters):

    # Clustering
    kmeans = KMeans(n_clusters=number_clusters, init='k-means++', n_init=10, random_state=0).fit(featurelist)

    # Copy images renamed by cluster
    # Check if target dir exists
    shutil.rmtree(targetdir, ignore_errors=True)   # очищення результатів попереднього запуску
    try:
        os.makedirs(targetdir)
    except OSError:
        pass
    # Copy with cluster name
    print("\n")
    for i, m in enumerate(kmeans.labels_):
        print("    Copy: %s / %s" % (i, len(kmeans.labels_)), end="\r")
        shutil.copy(filelist[i], targetdir + str(m) + "_" + os.path.basename(filelist[i]))

    return kmeans.labels_


# ===================== Ієрархічна кластеризація =====================
def Hierarchy(X, labelList, n_clusters):

    # будується дендрограма вхідних даних за допомогою SciPy
    linked = linkage(X, 'ward')
    plt.figure(figsize=(10, 7))
    dendrogram(linked, orientation='top', labels=labelList,
               distance_sort='descending', show_leaf_counts=True, leaf_rotation=90)   # вертикальні підписи
    plt.title('Дендрограма знімків (ознаки VGG16, метод Ward)')
    plt.tight_layout()
    plt.savefig(os.path.join(DIR, 'results', 'dendrogram.png'), dpi=120)
    plt.show()

    # за критерієм відстані формуються кластери даних
    cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward', metric='euclidean')
    cluster.fit_predict(X)

    return cluster.labels_


# ===================== Оцінювання кластеризації =====================
def choose_k(X, k_range=range(2, 9)):
    '''Метрики без розмітки для різних K; підсумкове K - округлене середнє оцінок трьох метрик.'''
    print(f"\n{'K':>4}{'силует':>10}{'К-Х':>8}{'Д-Б':>8}")
    rows = []
    for k in k_range:
        lab = KMeans(k, init='k-means++', n_init=10, random_state=0).fit_predict(X)
        rows.append((k, silhouette_score(X, lab), calinski_harabasz_score(X, lab), davies_bouldin_score(X, lab)))
        print(f'{k:>4}{rows[-1][1]:>10.3f}{rows[-1][2]:>8.2f}{rows[-1][3]:>8.3f}')
    rows = np.array(rows)
    votes = [int(rows[rows[:, 1].argmax(), 0]), int(rows[rows[:, 2].argmax(), 0]), int(rows[rows[:, 3].argmin(), 0])]
    k = int(round(np.mean(votes)))
    print(f'голоси метрик (силует, К-Х, Д-Б): {votes} -> K = {k}')
    return k


def evaluate(title, names, y_true, labels):
    '''Склад кластерів, чистота (частка знімків переважаючої категорії) та ARI.'''
    y_true = np.array(y_true)
    pure = sum(np.unique(y_true[labels == c], return_counts=True)[1].max() for c in np.unique(labels)) / len(y_true)
    print(f'\n{title}: чистота {pure:.2f}, ARI {adjusted_rand_score(y_true, labels):.2f}')
    for c in np.unique(labels):
        print(f'  кластер {c}: ' + ', '.join(n for n, l in zip(names, labels) if l == c))


# -------------------------- Головні виклики -----------------------------------
if __name__ == "__main__":

    # 1. Ознаки VGG16 для кожного знімка: початковий варіант та основний (усереднення по площі + L2)
    filelist, features_map = vgg16_features(imdir)
    filelist, featurelist = vgg16_features(imdir, pooling='avg')
    featurelist = normalize(featurelist)
    names = [os.path.splitext(os.path.basename(f))[0] for f in filelist]
    y_true = [n.rstrip('0123456789') for n in names]   # категорія з назви файлу - лише для перевірки
    print(f'знімків: {len(filelist)}, ознак на знімок: {features_map.shape[1]} (початковий варіант), '
          f'{featurelist.shape[1]} (основний)')
    evaluate(f'початковий варіант: k-means, K = {number_clusters}, карта ознак 7x7x512', names, y_true,
             KMeans(number_clusters, init='k-means++', n_init=10, random_state=0).fit_predict(features_map))

    # 2. Вибір K за метриками без розмітки
    k_metrics = choose_k(featurelist)

    # 3. k-means (K = 4 - кількість категорій) та копії знімків за кластерами
    labels = clustering_without_a_teacher(filelist, featurelist, targetdir, number_clusters)
    evaluate(f'k-means, K = {number_clusters}', names, y_true, labels)
    if k_metrics != number_clusters:
        evaluate(f'k-means, K = {k_metrics} (за метриками)', names, y_true,
                 KMeans(k_metrics, init='k-means++', n_init=10, random_state=0).fit_predict(featurelist))

    # 4. Ієрархічна кластеризація
    labels_h = Hierarchy(featurelist, names, number_clusters)
    evaluate(f'ієрархічна кластеризація, K = {number_clusters}', names, y_true, labels_h)
    print('\nКопії знімків за кластерами - у results/clusters/, дендрограма - results/dendrogram.png')
