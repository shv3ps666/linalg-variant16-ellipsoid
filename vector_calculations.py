"""
Вариант 16. Эллипсоид в задачах безопасности: зоны перехвата.
Модуль векторных и матричных вычислений (NumPy).

Реализует:
1. Матрично-векторное представление эллипсоида r^T * A * r = 1.
2. Векторные операции линейной алгебры: скалярное, векторное и смешанное произведения
   векторов полуосей, вычисление объёма V = (4/3)*pi*|(a_vec, [b_vec x c_vec])|.
3. Вычисление полуосей, фокусных расстояний и эксцентриситетов главных сечений.
4. Поиск наиболее удалённых точек на поверхности через нормы радиус-векторов ||r||.
5. Расчёт вектора градиента (нормали) n = grad F(M0) и проверку его ортогональности
   касательной плоскости через скалярное произведение.
6. Моделирование сдвига датчика на вектор высоты h_vec = (0, 0, h)^T и экспорт данных.
"""

from __future__ import annotations
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class EllipsoidSecurityZone:
    """Математическая и векторная модель эллипсоидальной зоны покрытия радара."""
    a2: float = 25.0
    b2: float = 16.0
    c2: float = 9.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def a(self) -> float:
        return math.sqrt(self.a2)

    @property
    def b(self) -> float:
        return math.sqrt(self.b2)

    @property
    def c(self) -> float:
        return math.sqrt(self.c2)

    @property
    def semi_axis_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Векторы главных полуосей эллипсоида в базисе (i, j, k)."""
        vec_a = np.array([self.a, 0.0, 0.0], dtype=float)
        vec_b = np.array([0.0, self.b, 0.0], dtype=float)
        vec_c = np.array([0.0, 0.0, self.c], dtype=float)
        return vec_a, vec_b, vec_c

    @property
    def matrix_A(self) -> np.ndarray:
        """Матрица квадратичной формы эллипсоида r^T @ A @ r = 1."""
        return np.diag([1.0 / self.a2, 1.0 / self.b2, 1.0 / self.c2])

    def quadratic_form(self, r_vec: np.ndarray) -> float:
        """Вычисляет значение r^T @ A @ r для произвольного радиус-вектора точки."""
        r = np.asarray(r_vec, dtype=float) - np.asarray(self.center, dtype=float)
        return float(r.T @ self.matrix_A @ r)

    def triple_product_volume(self) -> tuple[float, float]:
        """
        Вычисляет смешанное произведение векторов полуосей |(vec_a, [vec_b x vec_c])|
        и полный объём эллипсоида V = (4/3) * pi * |(vec_a, [vec_b x c_vec])|.
        """
        vec_a, vec_b, vec_c = self.semi_axis_vectors
        cross_bc = np.cross(vec_b, vec_c)
        scalar_triple = abs(float(np.dot(vec_a, cross_bc)))
        volume = (4.0 / 3.0) * math.pi * scalar_triple
        return scalar_triple, volume

    def gradient_normal(self, point: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        """
        Возвращает вектор нормали (градиент функции F(x,y,z) = x^2/a^2 + y^2/b^2 + z^2/c^2 - 1)
        в точке M0(x0, y0, z0): grad F(M0) = (2*x0/a^2, 2*y0/b^2, 2*z0/c^2).
        """
        x0, y0, z0 = np.asarray(point, dtype=float) - np.asarray(self.center, dtype=float)
        return np.array([
            2.0 * x0 / self.a2,
            2.0 * y0 / self.b2,
            2.0 * z0 / self.c2,
        ], dtype=float)

    def verify_tangent_orthogonality(self, point: np.ndarray | tuple[float, float, float]) -> dict[str, float]:
        """
        Векторная проверка: скалярное произведение вектора нормали n = grad F(M0)
        на любой вектор M0M, лежащий в касательной плоскости, равно нулю.
        """
        m0 = np.asarray(point, dtype=float)
        n_vec = self.gradient_normal(m0)

        # Строим два неколлинеарных вектора в касательной плоскости через векторное произведение
        ref_1 = np.array([0.0, 1.0, 0.0]) if abs(n_vec[0]) > 1e-6 else np.array([1.0, 0.0, 0.0])
        tau_1 = np.cross(n_vec, ref_1)
        tau_2 = np.cross(n_vec, tau_1)

        dot_1 = float(np.dot(n_vec, tau_1))
        dot_2 = float(np.dot(n_vec, tau_2))

        # Расстояние от начала координат O(0,0,0) до касательной плоскости (r0^T A r = 1):
        # Уравнение (1/2)*n_vec . r = 1  =>  d(O, Plane) = 1 / ||(1/2)*n_vec|| = 2 / ||n_vec||
        plane_dist_from_origin = 2.0 / float(np.linalg.norm(n_vec))
        return {
            "dot_n_tau1": dot_1,
            "dot_n_tau2": dot_2,
            "distance_origin_to_plane": plane_dist_from_origin,
        }

    @staticmethod
    def analyze_ellipse_section(semi_1: float, semi_2: float) -> dict[str, float]:
        """Вычисляет полуоси, фокусное расстояние, эксцентриситет и площадь сечения."""
        alpha = max(semi_1, semi_2)
        beta = min(semi_1, semi_2)
        focal_dist = math.sqrt(alpha**2 - beta**2)
        eccentricity = focal_dist / alpha
        area = math.pi * alpha * beta
        return {
            "semi_major": alpha,
            "semi_minor": beta,
            "focal_distance": focal_dist,
            "eccentricity": eccentricity,
            "area": area,
        }

    def find_farthest_points_vectorized(self, n_theta: int = 721, n_phi: int = 1440) -> dict:
        """
        Векторизованный поиск точек поверхности эллипсоида, наиболее удалённых от O(0,0,0),
        через евклидову норму радиус-векторов ||r|| = sqrt((r, r)).
        """
        theta = np.linspace(0.0, math.pi, n_theta)
        phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
        TH, PH = np.meshgrid(theta, phi, indexing="ij")

        # Массив радиус-векторов формы (N, 3)
        R_vecs = np.column_stack([
            (self.a * np.sin(TH) * np.cos(PH)).ravel(),
            (self.b * np.sin(TH) * np.sin(PH)).ravel(),
            (self.c * np.cos(TH)).ravel(),
        ])

        norms = np.linalg.norm(R_vecs, axis=1)
        max_norm = float(np.max(norms))
        min_norm = float(np.min(norms))

        mask = np.isclose(norms, max_norm, rtol=0.0, atol=1e-12)
        pts = R_vecs[mask]
        pts = np.where(np.abs(pts) < 1e-12, 0.0, pts)
        unique_pts = np.unique(np.round(pts, 6), axis=0)

        return {
            "max_distance": max_norm,
            "min_distance": min_norm,
            "farthest_points": unique_pts,
        }

    def analyze_sensor_elevation(self, h: float) -> dict[str, float | str]:
        """
        Анализ зоны покрытия при параллельном переносе датчика на вектор h_vec = (0, 0, h)^T.
        Уравнение: x^2/a^2 + y^2/b^2 + (z - h)^2/c^2 <= 1, поверхность земли z = 0.
        """
        z_low = max(0.0, h - self.c)
        u1 = z_low - h
        u2 = self.c
        integral_val = (u2 - u2**3 / (3.0 * self.c2)) - (u1 - u1**3 / (3.0 * self.c2))
        air_volume = math.pi * self.a * self.b * max(0.0, integral_val)

        rhs = 1.0 - (h**2) / self.c2
        if rhs > 1e-12:
            scale = math.sqrt(rhs)
            a_h = self.a * scale
            b_h = self.b * scale
            area_h = math.pi * a_h * b_h
            ecc_h = math.sqrt(1.0 - (b_h**2) / (a_h**2))
            regime = "Активный эллиптический периметр"
        elif abs(rhs) <= 1e-12:
            a_h, b_h, area_h, ecc_h = 0.0, 0.0, 0.0, 0.0
            regime = "Единственная точка касания O(0,0,0)"
        else:
            a_h, b_h, area_h, ecc_h = 0.0, 0.0, 0.0, 0.0
            regime = "Отрыв от земли (наземная слепая зона)"

        return {
            "h": round(h, 2),
            "a_ground": round(a_h, 4),
            "b_ground": round(b_h, 4),
            "ground_area": round(area_h, 4),
            "ground_eccentricity": round(ecc_h, 4),
            "z_min": round(h - self.c, 2),
            "z_max": round(h + self.c, 2),
            "air_volume": round(air_volume, 4),
            "regime": regime,
        }


def export_project_data(model: EllipsoidSecurityZone, data_dir: Path) -> tuple[Path, Path, Path]:
    """Сохраняет входные параметры, сводку векторных расчётов и CSV-таблицу высот в data/."""
    data_dir.mkdir(parents=True, exist_ok=True)

    input_path = data_dir / "variant16_input.json"
    input_payload = {
        "variant": 16,
        "title": "Эллипсоид в задачах безопасности: зоны перехвата",
        "equation": "x^2/25 + y^2/16 + z^2/9 = 1",
        "denominators": {"a2": model.a2, "b2": model.b2, "c2": model.c2},
        "protected_object_center": list(model.center),
    }
    input_path.write_text(json.dumps(input_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    triple_prod, vol = model.triple_product_volume()
    sec_x0 = model.analyze_ellipse_section(model.b, model.c)
    sec_y0 = model.analyze_ellipse_section(model.a, model.c)
    sec_z0 = model.analyze_ellipse_section(model.a, model.b)
    exp = model.find_farthest_points_vectorized()
    m1 = exp["farthest_points"][-1]  # (+5.0, 0.0, 0.0)
    grad_m1 = model.gradient_normal(m1)
    orth_check = model.verify_tangent_orthogonality(m1)

    summary_path = data_dir / "calculation_results.json"
    summary_payload = {
        "semi_axes": {"a": model.a, "b": model.b, "c": model.c},
        "matrix_A_diagonal": np.diag(model.matrix_A).tolist(),
        "scalar_triple_product_abc": triple_prod,
        "volume_exact": "80 * pi",
        "volume_numeric": round(vol, 6),
        "sections": {
            "x_eq_0_Oyz": {k: round(v, 6) for k, v in sec_x0.items()},
            "y_eq_0_Oxz": {k: round(v, 6) for k, v in sec_y0.items()},
            "z_eq_0_Oxy": {k: round(v, 6) for k, v in sec_z0.items()},
        },
        "farthest_point_experiment": {
            "max_distance_R": exp["max_distance"],
            "min_distance_R": exp["min_distance"],
            "points": exp["farthest_points"].tolist(),
            "gradient_at_M1_5_0_0": grad_m1.tolist(),
            "tangent_plane_at_M1": "x = 5",
            "orthogonality_verification": orth_check,
        },
    }
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = data_dir / "elevation_analysis.csv"
    heights = [round(0.2 * i, 2) for i in range(21)]  # h от 0.0 до 4.0 с шагом 0.2
    rows = [model.analyze_sensor_elevation(hv) for hv in heights]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return input_path, summary_path, csv_path
