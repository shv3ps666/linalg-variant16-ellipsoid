"""
Вариант 16. Эллипсоид в задачах безопасности: зоны перехвата.
Единая точка входа: выполняет векторные расчёты, сохраняет данные в data/
и генерирует все графики в figures/.

Использование:
    python main.py                # Расчёты + экспорт таблиц и PNG-графиков
    python main.py --interactive  # Дополнительно открывает интерактивное 3D-окно (удобно для демонстрации!)
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from vector_calculations import EllipsoidSecurityZone, export_project_data
from visualize import generate_all_figures, show_interactive_3d_window


def print_console_report(model: EllipsoidSecurityZone) -> None:
    vec_a, vec_b, vec_c = model.semi_axis_vectors
    triple_prod, vol = model.triple_product_volume()
    sec_x0 = model.analyze_ellipse_section(model.b, model.c)
    sec_y0 = model.analyze_ellipse_section(model.a, model.c)
    sec_z0 = model.analyze_ellipse_section(model.a, model.b)
    exp = model.find_farthest_points_vectorized()

    print("=" * 76)
    print("ПРОЕКТ ПО ЛИНЕЙНОЙ АЛГЕБРЕ — ВАРИАНТ 16")
    print("Тема: Эллипсоид в задачах безопасности: зоны перехвата")
    print("Уравнение: x^2/25 + y^2/16 + z^2/9 = 1, охраняемый объект O(0, 0, 0)")
    print("=" * 76)

    print("\n1. ВЕКТОРЫ ПОЛУОСЕЙ И МАТРИЦА КВАДРАТИЧНОЙ ФОРМЫ:")
    print(f"   a_vec = {vec_a}  (|a_vec| = a = {model.a:.1f})")
    print(f"   b_vec = {vec_b}  (|b_vec| = b = {model.b:.1f})")
    print(f"   c_vec = {vec_c}  (|c_vec| = c = {model.c:.1f})")
    print(f"   Диагональ матрицы A: {np.round(np.diag(model.matrix_A), 6)}")

    print("\n2. ГЛАВНЫЕ КООРДИНАТНЫЕ СЕЧЕНИЯ И ЭКСЦЕНТРИСИТЕТЫ:")
    print(f"   • x = 0 (Oyz): y^2/16 + z^2/9 = 1  -> полуоси (4, 3), f = sqrt(7) ≈ {sec_x0['focal_distance']:.4f}, e = {sec_x0['eccentricity']:.6f}")
    print(f"   • z = 0 (Oxy): x^2/25 + y^2/16 = 1 -> полуоси (5, 4), f = {sec_z0['focal_distance']:.4f},          e = {sec_z0['eccentricity']:.6f}")
    print(f"   • y = 0 (Oxz): x^2/25 + z^2/9 = 1  -> полуоси (5, 3), f = {sec_y0['focal_distance']:.4f},          e = {sec_y0['eccentricity']:.6f}")

    print("\n3. ОБЪЁМ ЗОНЫ ПОКРЫТИЯ (ЧЕРЕЗ СМЕШАННОЕ ПРОИЗВЕДЕНИЕ ВЕКТОРОВ ПОЛУОСЕЙ):")
    print(f"   |(a_vec, [b_vec x c_vec])| = {triple_prod:.2f}")
    print(f"   V = (4/3)*pi*abc = 80*pi ≈ {vol:.6f} куб. ед.")

    print("\n4. ЭКСПЕРИМЕНТ: НАИБОЛЕЕ УДАЛЁННАЯ ТОЧКА И КАСАТЕЛЬНАЯ ПЛОСКОСТЬ:")
    print(f"   Максимальная норма радиус-вектора ||r||_max = {exp['max_distance']:.6f} ед.")
    for pt in exp["farthest_points"]:
        grad = model.gradient_normal(pt)
        orth = model.verify_tangent_orthogonality(pt)
        sign_str = "+" if pt[0] > 0 else "-"
        print(f"   • Вершина M0 = ({pt[0]:+.1f}, {pt[1]:+.1f}, {pt[2]:+.1f}) | "
              f"Вектор нормали grad F = ({grad[0]:+.2f}, {grad[1]:+.2f}, {grad[2]:+.2f})")
        print(f"     Касательная плоскость: x = {sign_str}5.0 | "
              f"Скалярное произведение (n, tau) = {orth['dot_n_tau1']:.1f} (ортогональна!)")

    print("\n5. ИНЖЕНЕРНЫЙ АНАЛИЗ: СДВИГ ДАТЧИКА НА ВЕКТОР ВЫСОТЫ h_vec = (0, 0, h)^T:")
    header = f"   {'h':>4} | {'a(h)':>6} | {'b(h)':>6} | {'S_земли':>9} | {'V_воздуха':>10} | Режим на уровне земли z = 0"
    print(header)
    print("   " + "-" * (len(header) - 3))
    for hv in [0.0, 1.0, 1.8, 2.4, 3.0, 4.0]:
        row = model.analyze_sensor_elevation(hv)
        print(f"   {row['h']:4.1f} | {row['a_ground']:6.3f} | {row['b_ground']:6.3f} | "
              f"{row['ground_area']:9.2f} | {row['air_volume']:10.2f} | {row['regime']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Вариант 16: Зоны перехвата (эллипсоид)")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Открыть интерактивное 3D-окно Matplotlib с возможностью вращения модели мышью",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    model = EllipsoidSecurityZone()

    print_console_report(model)

    in_file, sum_file, csv_file = export_project_data(model, project_root / "data")
    print("\nСохранены файлы данных:")
    for p in (in_file, sum_file, csv_file):
        print(f"   -> {p.relative_to(project_root)}")

    figs = generate_all_figures(project_root / "figures")
    print("\nСохранены графики визуализации:")
    for p in figs:
        print(f"   -> {p.relative_to(project_root)}")

    if args.interactive:
        print("\nЗапуск интерактивного 3D-окна...")
        show_interactive_3d_window()


if __name__ == "__main__":
    main()
