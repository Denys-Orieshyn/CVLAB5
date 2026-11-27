# ----------- Кластеризація та сегментація знімка ДЗЗ з ідентифікацією об'єктів (ЛР №5, група вимог 1) -----------------

'''
Функціонал (ЛР №5, група вимог 1): розширення задачі ідентифікації об'єктів ДЗЗ із попередніх лабораторних
робіт методами кластеризації та сегментації цифрового зображення - об'єкти кількох категорій на одному знімку.

Дані: data/lakes_google.png - Google Maps, супутниковий шар (Київ: два озера, лісосмуга, проспект,
багатоповерхова забудова). Кампус КПІ з ЛР №4 замінено на більш інформативну ділянку: на кампусі мало
категорій покриття, а дахи та асфальт майже однакові за кольором.

Етапи:
1. Базові методи сегментації: поріг Оцу + watershed, оператор Робертса.
2. Кластеризація пікселів k-means (K = 6) -> інтерпретація кластерів за кольором центрів:
   тіні; вода; рослинність; забудова та покриття.
3. Уточнення класів порогом Оцу (порогова сегментація):
   за текстурою (локальне СКВ яскравості) - вода гладка, крони дерев нерівні; затінений ліс - теж нерівний;
   за жовтизною b* - відкритий ґрунт / пісок відокремлюється від сірих дахів та асфальту.
4. Ідентифікація об'єктів за геометрією контуру:
   водойми; прямокутні будівлі (4 вершини); лінійні об'єкти (дороги); об'єкти складної форми.


Запуск:
    python main.py           - результати в консоль і results/, показ вікон;
    python main.py --no-show - без показу вікон.

Package            Version
------------------ -----------
matplotlib         3.11.2
numpy              1.26.4
opencv-python      4.8.0.76
scipy              1.17.1
'''

import os
import sys
import warnings

import cv2
import matplotlib
import numpy as np

if '--no-show' in sys.argv:
    matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402
from scipy import ndimage  # noqa: E402

warnings.filterwarnings('ignore')

DIR = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(DIR, 'data', 'lakes_google.png')
OUT = os.path.join(DIR, 'results')
os.makedirs(OUT, exist_ok=True)

K_CLUSTERS = 6      # кількість кластерів k-means
TEX_WINDOW = 9      # вікно локального СКВ яскравості (текстура), пікселів
MIN_AREA = 250      # мінімальна площа об'єкта, пікселів
WATER_AREA = 3000   # мінімальна площа водойми, пікселів
APPROX_EPS = 0.04   # точність апроксимації контуру (базове значення 0.02; контури дахів на знімку ДЗЗ нерівніші)
ROAD_ELONG = 5      # видовженість лінійного об'єкта (довга / коротка сторона прямокутника)
ROAD_LENGTH = 250   # мінімальна довжина лінійного об'єкта, пікселів (довгі будинки коротші)

CLASSES = ['тіні', 'вода', 'рослинність', 'забудова та покриття', 'відкритий ґрунт / пісок']
CLASS_COLORS = [(40, 40, 40), (200, 120, 0), (0, 160, 0), (200, 200, 200), (120, 190, 230)]   # BGR


# ===================== Сегментація на основі порога Оцу =====================
def Segment_Otsu(FileIm):
    # --------  завантаження файла
    img = cv2.imread(FileIm)
    b, g, r = cv2.split(img)
    rgb_img = cv2.merge([r, g, b])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # --------  фільтрація шуму
    kernel = np.ones((2, 2), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    # ------- контраст фону
    sure_bg = cv2.dilate(closing, kernel, iterations=3)
    # ------- пошук області переднього плану
    dist_transform = cv2.distanceTransform(sure_bg, cv2.DIST_L2, 3)
    # ------- визначення порогу за відношенням фон/передній план
    ret, sure_fg = cv2.threshold(dist_transform, 0.1 * dist_transform.max(), 255, 0)
    # ------- робота з іншою ділянкою
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    # ------- маркування
    ret, markers = cv2.connectedComponents(sure_fg)
    # ------- додавання дельти до міток для позбавлення від "0"
    markers = markers + 1
    # ------- метка невідомої області "0"
    markers[unknown == 255] = 0
    markers = cv2.watershed(img, markers)
    img[markers == -1] = [255, 0, 0]

    # ------- відображення результату
    plt.subplot(121), plt.imshow(rgb_img)
    plt.title('Input Image'), plt.xticks([]), plt.yticks([])
    plt.subplot(122), plt.imshow(img, 'gray')
    cv2.imwrite(os.path.join(OUT, 'segmentOTSU.jpg'), img)
    plt.title("Otsu's binary threshold"), plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.show()

    return


# ===================== Сегментація за оператором Робертса (векторизація) =====================
def Segment_Robert(FileIm):
    # --------  оператор Робертса
    roberts_cross_v = np.array([[1, 0], [0, -1]])
    roberts_cross_h = np.array([[0, 1], [-1, 0]])
    # --------  завантаження файла
    img = cv2.imread(FileIm, 0).astype('float64')
    img /= 255.0
    img_rbg = cv2.imread(FileIm)
    b, g, r = cv2.split(img_rbg)
    rgb_img = cv2.merge([r, g, b])

    # --------  прохід оператором Робертса
    vertical = ndimage.convolve(img, roberts_cross_v)
    horizontal = ndimage.convolve(img, roberts_cross_h)
    # --------  градієнтне перетворення
    edged_img = np.sqrt(np.square(horizontal) + np.square(vertical))
    edged_img *= 255

    # ------- відображення результату
    plt.subplot(121), plt.imshow(rgb_img)
    plt.title('Input Image'), plt.xticks([]), plt.yticks([])
    plt.subplot(122), plt.imshow(edged_img, 'gray')
    cv2.imwrite(os.path.join(OUT, 'segmentRobert.jpg'), edged_img)
    plt.title("Robert operator"), plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.show()

    return


# ===================== Сегментація методом k-means (параметр K, повернення кластерів) =====================
def Segment_kmeans(FileIm, K):
    # --------  завантаження файла
    img = cv2.imread(FileIm)
    img_rbg = cv2.imread(FileIm)
    b, g, r = cv2.split(img_rbg)
    rgb_img = cv2.merge([r, g, b])
    # --------  первинне перетворення
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    twoDimage = img.reshape((-1, 3))
    twoDimage = np.float32(twoDimage)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    attempts = 10
    cv2.setRNGSeed(0)   # відтворюваність результату
    # --------  ініціалізація методу kmeans
    ret, label, center = cv2.kmeans(twoDimage, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
    center = np.uint8(center)
    res = center[label.flatten()]
    edged_img = res.reshape((img.shape))

    # ------- відображення результату
    plt.subplot(121), plt.imshow(rgb_img)
    plt.title('Input Image'), plt.xticks([]), plt.yticks([])
    plt.subplot(122), plt.imshow(edged_img, 'gray')
    cv2.imwrite(os.path.join(OUT, 'segmentKmeans.jpg'), cv2.cvtColor(edged_img, cv2.COLOR_RGB2BGR))
    plt.title("kmeans operator"), plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.show()

    return label.reshape(img.shape[:2]), center


# ===================== Кластери -> класи покриття =====================
def split_otsu(cmap, src, dst, feature):
    '''Розділення класу src порогом Оцу за ознакою feature: пікселі вище порогу переходять до класу dst.'''
    t, _ = cv2.threshold(feature[cmap == src], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cmap[(cmap == src) & (feature > t)] = dst
    return t


def classify_clusters(image, label, center):
    '''
    Інтерпретація кластерів за центрами в просторі Lab:
    найтемніший - тіні; найзеленіший (мінімальне a*) - вода; інші з a* < 126 - рослинність;
    решта (сірі та бежеві) - забудова та покриття.
    Уточнення порогом Оцу на рівні пікселів:
    - вода -> рослинність, якщо текстура нерівна (крони дерев того ж бірюзово-зеленого відтінку);
    - тіні -> рослинність, якщо текстура нерівна (затінений ліс);
    - забудова та покриття -> відкритий ґрунт / пісок, якщо колір жовтуватий (b* вище порогу).
    '''
    lab = cv2.cvtColor(center.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(int)
    shadow, teal = lab[:, 0].argmin(), lab[:, 1].argmin()
    cls = np.array([0 if i == shadow else 1 if i == teal else 2 if lab[i, 1] < 126 else 3 for i in range(len(lab))])
    cmap = cls[label]

    # текстура - локальне СКВ яскравості у вікні TEX_WINDOW x TEX_WINDOW (x4 для шкали 0..255)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (TEX_WINDOW, TEX_WINDOW))
    tex = np.sqrt(np.maximum(cv2.blur(gray * gray, (TEX_WINDOW, TEX_WINDOW)) - mean * mean, 0))
    tex = np.uint8(np.clip(tex * 4, 0, 255))
    yellow = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 2]   # b*: синій - жовтий

    t1 = split_otsu(cmap, 1, 2, tex)
    t2 = split_otsu(cmap, 0, 2, tex)
    t3 = split_otsu(cmap, 3, 4, yellow)
    print(f'пороги Оцу: текстура вода/рослинність {t1 / 4:.1f}, тіні/рослинність {t2 / 4:.1f}; '
          f'b* покриття/ґрунт {t3:.0f}')

    return cv2.medianBlur(np.uint8(cmap), 5)   # прибрати поодинокі пікселі


# ===================== Контури та ідентифікація за геометрією =====================
def image_contours(image_entrance):
    cnts = cv2.findContours(image_entrance.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    return cnts


def image_recognition(image_entrance, image_cont, file_name):
    total = 0
    roads, complex_total = 0, 0                                # лінійні об'єкти та об'єкти складної форми
    for c in image_cont:
        if cv2.contourArea(c) < MIN_AREA:                      # відсікання шуму
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, APPROX_EPS * peri, True)
        (_, _), (w, h), _ = cv2.minAreaRect(c)                 # розміри контуру
        road = max(w, h) >= ROAD_ELONG * min(w, h) and max(w, h) >= ROAD_LENGTH
        # ---------------- головна ідея ідентифікації ---------------------------
        # ---------- якщо у контура 4 вершини, то це об'єкт ---------------------
        if len(approx) == 4 and not road:
            cv2.drawContours(image_entrance, [approx], -1, (0, 255, 0), 3)
            total += 1
        elif road:                                             # лінійний об'єкт (дорога)
            cv2.drawContours(image_entrance, [c], -1, (0, 255, 255), 2)
            roads += 1
        else:                                                  # об'єкт складної форми
            cv2.drawContours(image_entrance, [c], -1, (255, 0, 0), 2)
            complex_total += 1

    print("Знайдено {0} сегмент(а) прямокутних об'єктів".format(total))
    print("Знайдено {0} лінійних об'єкт(а) та {1} об'єкт(а) складної форми".format(roads, complex_total))
    cv2.imwrite(file_name, image_entrance)
    plt.imshow(cv2.cvtColor(image_entrance, cv2.COLOR_BGR2RGB))
    plt.show()

    return


# -------------------------- Головні виклики -----------------------------------
if __name__ == '__main__':

    # 1. Базові методи сегментації (поріг Оцу + watershed, оператор Робертса)
    Segment_Otsu(FILE)
    Segment_Robert(FILE)

    # 2-3. Кластеризація k-means -> класи покриття (вода / рослинність розділяються за текстурою)
    image = cv2.imread(FILE)
    label, center = Segment_kmeans(FILE, K_CLUSTERS)
    cmap = classify_clusters(image, label, center)
    print('класи покриття: ' + ', '.join(f'{c} {np.mean(cmap == i):.1%}' for i, c in enumerate(CLASSES)))
    classes_vis = np.zeros_like(image)
    for i, color in enumerate(CLASS_COLORS):
        classes_vis[cmap == i] = color
    cv2.imwrite(os.path.join(OUT, 'classes.jpg'), np.hstack([image, classes_vis]))

    # 4. Ідентифікація об'єктів: водойми
    water = cv2.morphologyEx(np.uint8(cmap == 1) * 255, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    lakes = [c for c in image_contours(water) if cv2.contourArea(c) >= WATER_AREA]
    objects = image.copy()
    cv2.drawContours(objects, lakes, -1, (255, 255, 0), 3)
    print(f"\nЗнайдено {len(lakes)} водойм(и), площа: "
          + ', '.join(f'{cv2.contourArea(c) / cmap.size:.1%}' for c in lakes) + ' кадру')

    # 5. Ідентифікація об'єктів: будівлі та дороги на класі «забудова та покриття»
    built = np.uint8(cmap == 3) * 255
    built = cv2.morphologyEx(built, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    image_recognition(objects, image_contours(built), os.path.join(OUT, 'image_recognition.jpg'))
