"""
Вариант 16. Эллипсоид в задачах безопасности: зоны перехвата.
Модуль построения научной визуализации (3D-модель, главные сечения, подъём датчика).
"""

from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
if "--interactive" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

# Настройка шрифтов с поддержкой кириллицы и чистого академического стиля
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "figure.dpi": 180,
    "savefig.dpi": 220,
})


class Arrow3D(FancyArrowPatch):
    """Корректная 3D-стрелка для векторов (осей и градиента) в Matplotlib."""
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def plot_3d_ellipsoid_and_tangent(out_dir: Path) -> Path:
    """
    Рис. 1. 3D-модель эллипсоида x^2/25 + y^2/16 + z^2/9 = 1,
    главные координатные сечения, наиболее удалённая точка M1(5,0,0),
    вектор градиента grad F(M1) и касательная плоскость x = 5.
    """
    a, b, c = 5.0, 4.0, 3.0
    fig = plt.figure(figsize=(14.5, 6.8), facecolor="#F8FAFC")

    # Левая панель: основной изометрический 3D-вид с касательной плоскостью
    ax1 = fig.add_subplot(1, 2, 1, projection="3d", facecolor="#F8FAFC")
    # Правая панель: каркас + три главных сечения внутри эллипсоида
    ax2 = fig.add_subplot(1, 2, 2, projection="3d", facecolor="#F8FAFC")

    u = np.linspace(0, 2 * np.pi, 90)
    v = np.linspace(0, np.pi, 60)
    X = a * np.outer(np.cos(u), np.sin(v))
    Y = b * np.outer(np.sin(u), np.sin(v))
    Z = c * np.outer(np.ones_like(u), np.cos(v))

    t = np.linspace(0, 2 * np.pi, 300)

    # --- ПАНЕЛЬ 1: 3D-поверхность + эксперимент (M1 и касательная плоскость x = 5) ---
    ax1.plot_surface(
        X, Y, Z,
        cmap="winter", alpha=0.30, edgecolor="none", antialiased=True, shade=True
    )
    ax1.plot_wireframe(
        X, Y, Z, rstride=6, cstride=6, color="#1E40AF", alpha=0.18, linewidth=0.55
    )

    # Касательная плоскость x = 5 в окрестности точки M1(5, 0, 0)
    yp = np.linspace(-3.8, 3.8, 16)
    zp = np.linspace(-3.0, 3.0, 16)
    YP, ZP = np.meshgrid(yp, zp)
    XP = np.full_like(YP, 5.0)
    ax1.plot_surface(XP, YP, ZP, color="#F59E0B", alpha=0.36, edgecolor="#D97706", linewidth=0.35)

    # Рамка касательной плоскости для чёткости
    ax1.plot(
        [5, 5, 5, 5, 5], [-3.8, 3.8, 3.8, -3.8, -3.8], [-3.0, -3.0, 3.0, 3.0, -3.0],
        color="#B45309", linewidth=1.6, linestyle="--", label="Касательная плоскость x = 5"
    )

    # Координатные оси через центр
    ax1.plot([-6.2, 6.8], [0, 0], [0, 0], color="#475569", lw=1.0, ls=":")
    ax1.plot([0, 0], [-5.2, 5.2], [0, 0], color="#475569", lw=1.0, ls=":")
    ax1.plot([0, 0], [0, 0], [-4.2, 4.2], color="#475569", lw=1.0, ls=":")

    # Центр (охраняемый объект) и наиболее удалённые точки M1(5,0,0), M2(-5,0,0)
    ax1.scatter([0], [0], [0], color="#DC2626", s=75, zorder=10, label="Объект охраны O(0, 0, 0)")
    ax1.scatter([5], [0], [0], color="#D97706", edgecolor="#78350F", linewidth=1.2, s=85, zorder=12,
                label="Макс. удаление M₁(5, 0, 0), R = 5")
    ax1.scatter([-5], [0], [0], color="#F59E0B", edgecolor="#78350F", linewidth=1.0, s=55, zorder=11,
                label="Симметр. вершина M₂(-5, 0, 0)")

    # Радиус-вектор OM1 и вектор градиента (нормали) в M1 (масштабирован для наглядности)
    ax1.plot([0, 5], [0, 0], [0, 0], color="#DC2626", lw=2.2)
    arrow_grad = Arrow3D(
        [5.0, 6.7], [0.0, 0.0], [0.0, 0.0],
        mutation_scale=15, lw=2.2, arrowstyle="-|>", color="#B91C1C"
    )
    ax1.add_artist(arrow_grad)
    ax1.text(5.2, 0.3, 0.55, "∇F(M₁) = (2/5, 0, 0)", color="#991B1B", fontsize=9.2, fontweight="bold")
    ax1.text(5.0, 0.3, -0.85, "M₁(5,0,0)", color="#78350F", fontsize=9.0, fontweight="bold")
    ax1.text(0.2, 0.2, 0.4, "O(0,0,0)", color="#991B1B", fontsize=8.8, fontweight="bold")

    ax1.set_xlim(-6.2, 7.0)
    ax1.set_ylim(-5.2, 5.2)
    ax1.set_zlim(-4.2, 4.2)
    ax1.set_box_aspect((13.2, 10.4, 8.4))
    ax1.view_init(elev=23, azim=-42)
    ax1.set_xlabel("Ось X (a = 5)")
    ax1.set_ylabel("Ось Y (b = 4)")
    ax1.set_zlabel("Ось Z (c = 3)")
    ax1.set_title("А. 3D-зона покрытия и касательная плоскость в M₁(5, 0, 0)", pad=12)
    ax1.legend(loc="upper left", framealpha=0.92)

    # --- ПАНЕЛЬ 2: 3D-визуализация трёх главных координатных сечений ---
    ax2.plot_surface(X, Y, Z, color="#94A3B8", alpha=0.12, edgecolor="none")
    ax2.plot_wireframe(X, Y, Z, rstride=8, cstride=8, color="#64748B", alpha=0.16, linewidth=0.5)

    # Заполнение дисков сечений полупрозрачными поверхностями
    r_grid = np.linspace(0, 1, 15)
    t_grid = np.linspace(0, 2 * np.pi, 90)
    RG, TG = np.meshgrid(r_grid, t_grid)

    # z = 0 (Oxy) — синий/бирюзовый (наземный периметр)
    ax2.plot_surface(
        a * RG * np.cos(TG), b * RG * np.sin(TG), np.zeros_like(RG),
        color="#0284C7", alpha=0.22, edgecolor="none"
    )
    ax2.plot(a * np.cos(t), b * np.sin(t), np.zeros_like(t),
             color="#0369A1", lw=2.6, label="z = 0 (Oxy, земля): x²/25 + y²/16 = 1")

    # y = 0 (Oxz) — зелёный
    ax2.plot_surface(
        a * RG * np.cos(TG), np.zeros_like(RG), c * RG * np.sin(TG),
        color="#16A34A", alpha=0.20, edgecolor="none"
    )
    ax2.plot(a * np.cos(t), np.zeros_like(t), c * np.sin(t),
             color="#15803D", lw=2.4, label="y = 0 (Oxz, продольн.): x²/25 + z²/9 = 1")

    # x = 0 (Oyz) — фиолетовый
    ax2.plot_surface(
        np.zeros_like(RG), b * RG * np.cos(TG), c * RG * np.sin(TG),
        color="#9333EA", alpha=0.20, edgecolor="none"
    )
    ax2.plot(np.zeros_like(t), b * np.cos(t), c * np.sin(t),
             color="#7E22CE", lw=2.4, label="x = 0 (Oyz, поперечн.): y²/16 + z²/9 = 1")

    ax2.scatter([0], [0], [0], color="#DC2626", s=70, zorder=10, label="Центр O(0, 0, 0)")
    # Отметим вершины полуосей
    ax2.scatter([5, 0, 0], [0, 4, 0], [0, 0, 3], color="#0F172A", s=35, zorder=9)
    ax2.text(5.2, 0.1, 0.2, "(5,0,0)", fontsize=8.5, color="#0369A1", fontweight="bold")
    ax2.text(0.1, 4.2, 0.2, "(0,4,0)", fontsize=8.5, color="#7E22CE", fontweight="bold")
    ax2.text(0.1, 0.1, 3.25, "(0,0,3)", fontsize=8.5, color="#15803D", fontweight="bold")

    ax2.set_xlim(-6.0, 6.0)
    ax2.set_ylim(-5.2, 5.2)
    ax2.set_zlim(-4.2, 4.2)
    ax2.set_box_aspect((12.0, 10.4, 8.4))
    ax2.view_init(elev=24, azim=-38)
    ax2.set_xlabel("Ось X (a = 5)")
    ax2.set_ylabel("Ось Y (b = 4)")
    ax2.set_zlabel("Ось Z (c = 3)")
    ax2.set_title("Б. Главные координатные сечения эллипсоида в 3D", pad=12)
    ax2.legend(loc="upper left", framealpha=0.92)

    fig.suptitle(
        "Вариант 16. Зона действия радара: x²/25 + y²/16 + z²/9 = 1 (V = 80π ≈ 251.33 куб. ед.)",
        fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = out_dir / "fig1_ellipsoid_3d_tangent.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_principal_sections_2d(out_dir: Path) -> Path:
    """
    Рис. 2. Три главных координатных сечения в едином масштабе 1:1
    с отмеченными полуосями, фокусами и эксцентриситетами.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.3), facecolor="#F8FAFC")
    t = np.linspace(0, 2 * np.pi, 400)

    specs = [
        {
            "ax": axes[0],
            "title": "Сечение z = 0 (плоскость Oxy — ЗЕМЛЯ)",
            "eq": r"$\frac{x^2}{25} + \frac{y^2}{16} = 1$",
            "u_semi": 5.0,
            "v_semi": 4.0,
            "u_label": "Ось X (фронт, ед.)",
            "v_label": "Ось Y (фланг, ед.)",
            "color": "#0284C7",
            "fill": "#BAE6FD",
            "ecc_str": "e = 3/5 = 0.6000",
            "f_str": "f = 3.00",
            "area_str": "S = 20π ≈ 62.83",
        },
        {
            "ax": axes[1],
            "title": "Сечение x = 0 (плоскость Oyz — ПОПЕРЕЧНОЕ)",
            "eq": r"$\frac{y^2}{16} + \frac{z^2}{9} = 1$",
            "u_semi": 4.0,
            "v_semi": 3.0,
            "u_label": "Ось Y (фланг, ед.)",
            "v_label": "Ось Z (высота, ед.)",
            "color": "#7E22CE",
            "fill": "#E9D5FF",
            "ecc_str": "e = √7 / 4 ≈ 0.6614",
            "f_str": "f = √7 ≈ 2.65",
            "area_str": "S = 12π ≈ 37.70",
        },
        {
            "ax": axes[2],
            "title": "Сечение y = 0 (плоскость Oxz — ПРОДОЛЬНОЕ)",
            "eq": r"$\frac{x^2}{25} + \frac{z^2}{9} = 1$",
            "u_semi": 5.0,
            "v_semi": 3.0,
            "u_label": "Ось X (фронт, ед.)",
            "v_label": "Ось Z (высота, ед.)",
            "color": "#15803D",
            "fill": "#BBF7D0",
            "ecc_str": "e = 4/5 = 0.8000",
            "f_str": "f = 4.00",
            "area_str": "S = 15π ≈ 47.12",
        },
    ]

    for sp in specs:
        ax = sp["ax"]
        ax.set_facecolor("#FFFFFF")
        u_a, v_b = sp["u_semi"], sp["v_semi"]
        f_c = math.sqrt(u_a**2 - v_b**2)

        u_vals = u_a * np.cos(t)
        v_vals = v_b * np.sin(t)

        ax.fill(u_vals, v_vals, color=sp["fill"], alpha=0.50)
        ax.plot(u_vals, v_vals, color=sp["color"], lw=2.5, label=sp["eq"])

        # Координатные оси
        ax.axhline(0, color="#64748B", lw=0.9, ls="--")
        ax.axvline(0, color="#64748B", lw=0.9, ls="--")

        # Полуоси (утолщённые отрезки)
        ax.plot([0, u_a], [0, 0], color="#0F172A", lw=2.0)
        ax.plot([0, 0], [0, v_b], color="#334155", lw=2.0, ls="-.")

        # Центр и фокусы
        ax.scatter([0], [0], color="#DC2626", s=55, zorder=6, label="Объект O(0, 0)")
        ax.scatter([-f_c, f_c], [0, 0], color="#EA580C", marker="D", s=45, zorder=6,
                   label=f"Фокусы F₁,₂ (±{f_c:.2f}, 0)")

        # Подписи вершин и полуосей
        ax.annotate(f"+{u_a:.0f}", xy=(u_a, 0), xytext=(u_a + 0.18, 0.25),
                    fontsize=9.2, fontweight="bold", color=sp["color"])
        ax.annotate(f"+{v_b:.0f}", xy=(0, v_b), xytext=(0.2, v_b + 0.22),
                    fontsize=9.2, fontweight="bold", color=sp["color"])

        # Информационная карточка с параметрами
        info_txt = f"{sp['ecc_str']}\n{sp['f_str']}\n{sp['area_str']}"
        ax.text(
            -5.55, -5.45, info_txt,
            fontsize=8.9,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor=sp["color"], alpha=0.94),
        )

        ax.set_xlim(-5.9, 5.9)
        ax.set_ylim(-5.9, 5.9)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.55, color="#CBD5E1")
        ax.set_xlabel(sp["u_label"])
        ax.set_ylabel(sp["v_label"])
        ax.set_title(sp["title"], fontsize=11.0, pad=10)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "Главные сечения эллипсоида координатными плоскостями (единый масштаб 1:1)",
        fontsize=13.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()

    out_path = out_dir / "fig2_principal_sections.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sensor_elevation_analysis(out_dir: Path) -> Path:
    """
    Рис. 3. Инженерная интерпретация: влияние подъёма датчика на высоту h (сдвиг по оси Oz)
    на вертикальный профиль, наземное пятно перехвата (z = 0) и баланс «земля — воздух».
    """
    a, b, c = 5.0, 4.0, 3.0
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), facecolor="#F8FAFC")
    t = np.linspace(0, 2 * np.pi, 400)

    # --- Панель 1: Вертикальный разрез Oxz (y = 0) при разных высотах подвеса h ---
    ax1 = axes[0]
    ax1.set_facecolor("#FFFFFF")
    ax1.axhspan(-3.8, 0.0, color="#E2E8F0", alpha=0.65, label="Грунт (z < 0)")
    ax1.axhline(0, color="#334155", lw=2.2, label="Уровень земли (z = 0)")

    heights_vert = [
        (0.0, "#0284C7", "-", "h = 0.0 (на земле, a₀ = 5.0)"),
        (1.8, "#16A34A", "--", "h = 1.8 (мачта, a_зем = 4.0)"),
        (3.0, "#D97706", "-.", "h = 3.0 (касание земли в O)"),
        (4.0, "#DC2626", ":", "h = 4.0 (отрыв: слепая зона!)"),
    ]
    for h_val, col, ls, lbl in heights_vert:
        ax1.plot(a * np.cos(t), h_val + c * np.sin(t), color=col, lw=2.2, ls=ls, label=lbl)
        ax1.scatter([0], [h_val], color=col, s=38, zorder=6)

    # Подсветка слепой зоны для h = 4.0
    ax1.annotate(
        "Наземная мёртвая\nзона при h > 3",
        xy=(0.0, 0.5), xytext=(1.6, -2.5),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
        fontsize=8.8, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#DC2626")
    )

    ax1.set_xlim(-6.0, 6.0)
    ax1.set_ylim(-3.6, 10.2)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.set_xlabel("Ось X (горизонтальная дальность, ед.)")
    ax1.set_ylabel("Высота Z (ед.)")
    ax1.set_title("А. Вертикальный профиль (y = 0) при подъёме h", fontsize=11.0)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # --- Панель 2: Сечение на уровне земли (z = 0) при разных h ---
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    heights_ground = [
        (0.0, "#0369A1", "-", 2.5, "h = 0.0: 5.0 × 4.0 (S = 62.8)"),
        (1.8, "#15803D", "--", 2.1, "h = 1.8: 4.0 × 3.2 (S = 40.2)"),
        (2.4, "#9333EA", "-.", 2.0, "h = 2.4: 3.0 × 2.4 (S = 22.6)"),
        (2.85, "#EA580C", ":", 1.9, "h = 2.85: 1.56 × 1.25 (S = 6.1)"),
    ]
    for h_val, col, ls, lw, lbl in heights_ground:
        k = math.sqrt(1.0 - (h_val**2) / (c**2))
        ax2.plot(a * k * np.cos(t), b * k * np.sin(t), color=col, ls=ls, lw=lw, label=lbl)

    ax2.scatter([0], [0], color="#DC2626", s=65, zorder=8, label="h = 3.0: точка (0,0), при h>3: ∅")
    ax2.axhline(0, color="#64748B", lw=0.8, ls=":")
    ax2.axvline(0, color="#64748B", lw=0.8, ls=":")
    ax2.text(
        -5.6, -6.4,
        "Все эллипсы подобны! Эксцентриситет инвариантен: e(h) = 3/5 = 0.6",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F9FF", edgecolor="#0284C7")
    )
    ax2.set_xlim(-6.0, 6.0)
    ax2.set_ylim(-6.9, 6.9)
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.set_xlabel("Ось X на земле (ед.)")
    ax2.set_ylabel("Ось Y на земле (ед.)")
    ax2.set_title("Б. Сужение наземного периметра (z = 0)", fontsize=11.0)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # --- Панель 3: Компромисс (Trade-off) между площадью на земле и воздушным объёмом ---
    ax3 = axes[2]
    ax3.set_facecolor("#FFFFFF")
    h_grid = np.linspace(0.0, 4.2, 300)
    s_ground = np.where(h_grid <= c, math.pi * a * b * (1.0 - (h_grid**2) / (c**2)), 0.0)

    v_air = []
    for hv in h_grid:
        u1 = max(0.0, hv - c) - hv
        u2 = c
        val = (u2 - u2**3 / (3 * c**2)) - (u1 - u1**3 / (3 * c**2))
        v_air.append(math.pi * a * b * val)
    v_air = np.array(v_air)

    color_s = "#0284C7"
    color_v = "#15803D"

    l1 = ax3.plot(h_grid, s_ground, color=color_s, lw=2.5, label="Площадь на земле S(h), кв. ед.")
    ax3.fill_between(h_grid, 0, s_ground, color=color_s, alpha=0.12)
    ax3.axvline(3.0, color="#DC2626", lw=1.6, ls="--")
    ax3.text(3.06, 36.0, "Критическая\nвысота h = c = 3\n(отрыв от земли)", color="#B91C1C",
             fontsize=8.5, fontweight="bold")

    ax3_twin = ax3.twinx()
    l2 = ax3_twin.plot(h_grid, v_air, color=color_v, lw=2.5, ls="-.", label="Воздушный объём V_возд(h), куб. ед.")

    ax3.set_xlim(0.0, 4.2)
    ax3.set_ylim(0.0, 70.0)
    ax3_twin.set_ylim(100.0, 275.0)
    ax3.grid(True, ls=":", alpha=0.55)
    ax3.set_xlabel("Высота установки датчика h (ед.)")
    ax3.set_ylabel("Площадь наземной зоны S(h), кв. ед.", color=color_s, fontweight="bold")
    ax3_twin.set_ylabel("Надземный объём V_возд(h), куб. ед.", color=color_v, fontweight="bold")
    ax3.set_title("В. Инженерный компромисс «Земля — Воздух»", fontsize=11.0)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax3.legend(lines, labels, loc="lower left", fontsize=8.2, framealpha=0.94)

    fig.suptitle(
        "Инженерный анализ сдвига датчика по оси Oz: x²/25 + y²/16 + (z − h)²/9 = 1",
        fontsize=13.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()

    out_path = out_dir / "fig3_sensor_elevation_analysis.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = plot_3d_ellipsoid_and_tangent(out_dir)
    p2 = plot_principal_sections_2d(out_dir)
    p3 = plot_sensor_elevation_analysis(out_dir)
    return [p1, p2, p3]


def show_interactive_3d_window() -> None:
    """Открывает интерактивное 3D-окно модели эллипсоида для демонстрации и вращения мышью."""
    a, b, c = 5.0, 4.0, 3.0
    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    u = np.linspace(0, 2 * np.pi, 75)
    v = np.linspace(0, np.pi, 50)
    X = a * np.outer(np.cos(u), np.sin(v))
    Y = b * np.outer(np.sin(u), np.sin(v))
    Z = c * np.outer(np.ones_like(u), np.cos(v))
    t = np.linspace(0, 2 * np.pi, 300)

    ax.plot_surface(X, Y, Z, cmap="winter", alpha=0.25, edgecolor="none")
    ax.plot_wireframe(X, Y, Z, rstride=6, cstride=6, color="#1E40AF", alpha=0.18, lw=0.55)
    ax.plot(a * np.cos(t), b * np.sin(t), np.zeros_like(t), color="#0284C7", lw=2.5, label="z = 0 (Земля, Oxy)")
    ax.plot(a * np.cos(t), np.zeros_like(t), c * np.sin(t), color="#15803D", lw=2.2, label="y = 0 (Oxz)")
    ax.plot(np.zeros_like(t), b * np.cos(t), c * np.sin(t), color="#7E22CE", lw=2.2, label="x = 0 (Oyz)")

    YP, ZP = np.meshgrid(np.linspace(-3.6, 3.6, 12), np.linspace(-2.8, 2.8, 12))
    ax.plot_surface(np.full_like(YP, 5.0), YP, ZP, color="#F59E0B", alpha=0.35)
    ax.scatter([0], [0], [0], color="#DC2626", s=70, label="Объект охраны O(0, 0, 0)")
    ax.scatter([5, -5], [0, 0], [0, 0], color="#D97706", s=75, label="Макс. удаление M₁,₂(±5, 0, 0)")

    ax.set_xlim(-6.2, 6.8)
    ax.set_ylim(-5.2, 5.2)
    ax.set_zlim(-4.2, 4.2)
    ax.set_box_aspect((13.0, 10.4, 8.4))
    ax.set_xlabel("Ось X (a = 5)")
    ax.set_ylabel("Ось Y (b = 4)")
    ax.set_zlabel("Ось Z (c = 3)")
    ax.set_title("Интерактивная 3D-модель зоны покрытия радара: x²/25 + y²/16 + z²/9 = 1")
    ax.legend(loc="upper left")
    plt.show()


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "figures"
    generated = generate_all_figures(out_dir)
    print("Сгенерированы иллюстрации проекта:")
    for p in generated:
        print(f"  -> {p}")
    if "--interactive" in sys.argv:
        show_interactive_3d_window()


if __name__ == "__main__":
    main()
