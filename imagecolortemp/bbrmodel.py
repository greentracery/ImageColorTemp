##
## ImageColorTemp blackbody radiation model
## - Convert RGB color values to color temperature (K)
## - Преобразование значений цвета RGB в цветовую температуру (K)
##
## https://github.com/greentracery/ImageColorTemp
##
## Based on Mitchell Charity's blackbody data model
## See also http://www.vendian.org/mncharity/dir3/blackbody/UnstableURLs/bbr_color.html
## Fields:
##  K     temperature (K)
##  CMF   {" 2deg","10deg"}
##          either CIE 1931  2 degree CMFs with Judd Vos corrections
##              or CIE 1964 10 degree CMFs
##  x y   chromaticity coordinates
##  P     power in semi-arbitrary units
##  R G B {0-1}, normalized, mapped to gamut, logrithmic
##        (sRGB primaries and gamma correction)
##  r g b {0-255}
##  #rgb  {00-ff}
##

import math
import os
from typing import Dict, Iterable, List, Optional, Tuple, Union
import numpy as np

Number = Union[int, float]


class ColorTempModel:
    """Blackbody radiation data model (Based on Mitchell Charity's blackbody data model),
    that links parameters such as:
    - temperature (K)
    - R G B, normalized, mapped to gamut, logarithmic (sRGB primaries and gamma correction)
    - r g b (0-255)
    - CIE 1931 2 degree color matching functions (CIE, 1932) with Judd-Vos corrections.
    - or CIE 1964 10 degree color matching functions

    Модель данных излучения абсолютно черного тела (на основе модели Митчелла Черити),
    которая связывает такие параметры, как:
    - температура (K)
    - R G B, нормализованные, приведенные к цветовому охвату, логарифмические (основные цвета sRGB и гамма-коррекция)
    - r g b (0-255)
    - функции сложения цветов CIE 1931 для 2 градусов (CIE, 1932) с поправками Джадда-Воса
    - или функции сложения цветов CIE 1964 для 10 градусов
    """

    data_model_file = r'bbr_color.txt'

    # Normalized RGB colors form a unit 3D cube with coordinates in [0, 1]^3.
    # The maximum possible Euclidean distance between any two points in this cube
    # is the length of its main space diagonal (e.g., from black [0, 0, 0] to white [1, 1, 1]):
    # sqrt((1 - 0)^2 + (1 - 0)^2 + (1 - 0)^2) = sqrt(3) ≈ 1.732.
    # Dividing by this constant normalizes the distance strictly into the [0.0, 1.0] range.
    _MAX_RGB_DISTANCE = math.sqrt(3)

    def __init__(self, data_path: Optional[str] = None):
        """Initialize the ColorTempModel by loading blackbody radiation data from a file.
        Инициализирует модель ColorTempModel, загружая данные об излучении абсолютно черного тела из файла.

        :param data_path: Optional path to the data file (bbr_color.txt). Defaults to 'data/bbr_color.txt' relative to this file.
                          Необязательный путь к файлу данных (bbr_color.txt). По умолчанию 'data/bbr_color.txt' относительно текущего файла.
        """
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'data', self.data_model_file
            )

        raw_data: Dict[str, Dict[str, List]] = {}

        with open(data_path, 'r', encoding='utf-8') as file:
            for line in file:
                stripped = line.strip()
                # Skip empty lines and comment headers
                if not stripped or stripped.startswith('#'):
                    continue

                parts = stripped.split()
                # Expected columns in bbr_color.txt:
                # [0]=K, [1]="K", [2]=CMF, [3]=x, [4]=y, [5]=P, [6]=R, [7]=G, [8]=B, [9]=r, [10]=g, [11]=b, [12]=#rgb
                if len(parts) < 8:
                    continue

                try:
                    temp_k = int(parts[0])
                    cmf = parts[2]
                    rn = float(parts[6])
                    gn = float(parts[7])
                    bn = float(parts[8])
                except ValueError:
                    # Skip any non-data text lines that don't start with '#'
                    continue

                if cmf not in raw_data:
                    raw_data[cmf] = {'temps': [], 'rgb_norm': []}

                raw_data[cmf]['temps'].append(temp_k)
                raw_data[cmf]['rgb_norm'].append([rn, gn, bn])

        if not raw_data:
            raise ValueError("No valid blackbody data found in file: {}".format(data_path))

        self.temps: Dict[str, np.ndarray] = {}
        self.rgb_norm_matrix: Dict[str, np.ndarray] = {}

        for cmf, values in raw_data.items():
            self.temps[cmf] = np.array(values['temps'], dtype=np.int32)
            self.rgb_norm_matrix[cmf] = np.array(values['rgb_norm'], dtype=np.float64)

    def _validate_cmf(self, cmf: str) -> None:
        """Validate that the specified color matching function (CMF) exists in the loaded data.
        Проверяет, что указанная функция сложения цветов (CMF) существует в загруженных данных.

        :param cmf: Color matching function identifier ('10deg', '2deg') / Идентификатор функции сложения цветов ('10deg', '2deg')
        :raises ValueError: If CMF is not found / Если CMF не найдена
        """
        if cmf not in self.temps:
            available = ', '.join("'{}'".format(k) for k in self.temps.keys())
            raise ValueError("Unknown CMF: '{}'. Available values: {}".format(cmf, available))

    def get_color_temp_from_rgbn(
        self, rn: float, gn: float, bn: float, cmf: str = '10deg'
    ) -> Tuple[int, float]:
        """Return nearest color temperature for RGB (normalized) using blackbody data model.
        Возвращает ближайшую цветовую температуру для нормализованного RGB, используя модель данных излучения абсолютно черного тела.

        :param rn: Red value (normalized 0..1) / Значение красного канала (нормализованное 0..1)
        :param gn: Green value (normalized 0..1) / Значение зеленого канала (нормализованное 0..1)
        :param bn: Blue value (normalized 0..1) / Значение синего канала (нормализованное 0..1)
        :param cmf: Color matching function ('10deg', '2deg') / Функция сложения цветов ('10deg', '2deg')
        :return: tuple (color temperature (K), similarity (0..1)) / кортеж (цветовая температура (K), схожесть (0..1))
        """
        self._validate_cmf(cmf)
        
        # представляем нормированные r, g, b текущего кадра как вектор [r,g,b]
        # и вычисляем евклидово расстояние поэлементно для каждой строки матрицы bgr-модели
        # (используем механизм broadcasting в NumPy):
        target = np.array([rn, gn, bn], dtype=np.float64)
        distances = np.linalg.norm(self.rgb_norm_matrix[cmf] - target, axis=1)
        
        # выбираем ближайшее значение bgr-модели:
        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])

        similarity = max(0.0, round(1.0 - (min_dist / self._MAX_RGB_DISTANCE), 2))

        return int(self.temps[cmf][min_idx]), similarity

    def get_color_temp_from_rgb(
        self, r: int, g: int, b: int, cmf: str = '10deg'
    ) -> Tuple[int, float]:
        """Return nearest color temperature for RGB (0..255) using blackbody data model.
        Возвращает ближайшую цветовую температуру для RGB (0..255), используя модель данных излучения абсолютно черного тела.

        :param r: Red value (0..255) / Значение красного канала (0..255)
        :param g: Green value (0..255) / Значение зеленого канала (0..255)
        :param b: Blue value (0..255) / Значение синего канала (0..255)
        :param cmf: Color matching function ('10deg', '2deg') / Функция сложения цветов ('10deg', '2deg')
        :return: tuple (color temperature (K), similarity (0..1)) / кортеж (цветовая температура (K), схожесть (0..1))
        """
        rn, gn, bn = self.rgb_normalize(r, g, b)
        return self.get_color_temp_from_rgbn(rn, gn, bn, cmf)

    def get_color_temp_batch(
        self, rgb_array: np.ndarray, cmf: str = '10deg', is_normalized: bool = False
    ) -> np.ndarray:
        """Return nearest color temperatures for an array of RGB values of shape (..., 3).
        Возвращает ближайшие цветовые температуры для массива значений RGB формы (..., 3).

        :param rgb_array: NumPy array of shape (N, 3) or image (H, W, 3) / Массив NumPy формы (N, 3) или изображение (H, W, 3)
        :param cmf: Color matching function ('10deg', '2deg') / Функция сложения цветов ('10deg', '2deg')
        :param is_normalized: Set True if input values are already in 0..1 range / Установите True, если входные значения уже в диапазоне 0..1
        :return: NumPy array of color temperatures (K) with shape matching rgb_array.shape[:-1] / Массив NumPy цветовых температур (K) формы rgb_array.shape[:-1]
        """
        self._validate_cmf(cmf)

        original_shape = rgb_array.shape[:-1]
        pixels = rgb_array.reshape(-1, 3).astype(np.float64)
        
        # нормализация:
        if not is_normalized:
            max_vals = np.max(pixels, axis=1, keepdims=True)
            pixels = np.divide(pixels, max_vals, out=np.zeros_like(pixels), where=max_vals != 0)
        
        # вместо создания трехмерного массива разниц используем формулу раскрытия квадрата разности векторов,
        # затем используем матричное умножение
        # (см. так же скалярное произведение векторов и теорему косинусов:
        #  (a-b)^2 = a^2 - 2*(a*b) + b^2, где скалярное произведение векторов (a*b) равно 
        #  произведению длин векторов на косинус угла между ними)
        model = self.rgb_norm_matrix[cmf]
        dists_sq = (
            np.sum(pixels ** 2, axis=1, keepdims=True)
            + np.sum(model ** 2, axis=1)
            - 2 * (pixels @ model.T)
        )
        # ищем минимум для выбора ближайшего значения bgr-модели:
        min_indices = np.argmin(dists_sq, axis=1)
        result_temps = self.temps[cmf][min_indices]

        return result_temps.reshape(original_shape) # TODO: в тестах сравнить результаты batch-метода с эталонным вычислнием евклидова расстояния

    @staticmethod
    def closest_number(
        numbers: Optional[Iterable[Number]], target: Number
    ) -> Optional[Number]:
        """Return number from sequence, closest to target.
        Возвращает число из последовательности, ближайшее к целевому значению.

        :param numbers: sequence or iterable of numbers / последовательность или итерируемый объект чисел
        :param target: target number / целевое число
        :return: int | float | None / int | float | None
        """
        if numbers is None:
            return None
        nums = list(numbers)
        if not nums:
            return None
        return min(nums, key=lambda x: abs(x - target))

    @staticmethod
    def rgb_normalize(r: float, g: float, b: float) -> Tuple[float, float, float]:
        """Return normalized values for R, G, B (0..1).
        Возвращает нормализованные значения для R, G, B (0..1).

        :param r: Red channel value / Значение красного канала
        :param g: Green channel value / Значение зеленого канала
        :param b: Blue channel value / Значение синего канала
        :return: tuple of normalized (rn, gn, bn) values in 0..1 range / кортеж нормализованных значений (rn, gn, bn) в диапазоне 0..1
        """
        max_value = max(r, g, b)
        if max_value == 0:
            return 0.0, 0.0, 0.0

        k = 1.0 / max_value
        return round(r * k, 4), round(g * k, 4), round(b * k, 4)

    @staticmethod
    def rgb_from_normal(rn: float, gn: float, bn: float) -> Tuple[int, int, int]:
        """Return R, G, B values (0..255) from normalized (0..1).
        Возвращает значения R, G, B (0..255) из нормализованных (0..1).

        :param rn: Normalized red channel value (0..1) / Нормализованное значение красного канала (0..1)
        :param gn: Normalized green channel value (0..1) / Нормализованное значение зеленого канала (0..1)
        :param bn: Normalized blue channel value (0..1) / Нормализованное значение синего канала (0..1)
        :return: tuple of (r, g, b) values in 0..255 range / кортеж значений (r, g, b) в диапазоне 0..255
        """
        max_val = 255
        r = min(max_val, max(0, round(max_val * rn)))
        g = min(max_val, max(0, round(max_val * gn)))
        b = min(max_val, max(0, round(max_val * bn)))
        return r, g, b

    # Backward compatibility aliases
    getColorTempFromRGB = get_color_temp_from_rgb
    getColorTempFromRGBN = get_color_temp_from_rgbn
