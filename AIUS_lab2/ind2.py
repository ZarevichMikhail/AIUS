import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import HalfspaceIntersection, ConvexHull
from scipy.optimize import linprog
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Исходные неравенства
halfspaces = np.array([
    [-5, -17, -51, -83],
    [15, -39, -207, -111],
    [5, -55, -45, -355],
    [-15, -33, 111, -297],
    [-5, 1, 33, -11],
    [5, -7, -21, -43]
])

C_orig = halfspaces[:, :-1]
d_orig = -halfspaces[:, -1]

# ШАГ 1: Проверка на совместимость (есть ли вообще решения)
# Пытаемся найти хотя бы одну точку, минимизируя фиктивную функцию
test_res = linprog(c = [0, 0, 0], A_ub = C_orig, b_ub = d_orig, bounds = (None, None))

if not test_res.success:
    print("❌ Построение невозможно: Система не имеет решений. Неравенства противоречат друг другу.")
else:
    print("✅ Решения существуют. Пробуем построить фигуру...")

    # ШАГ 2: Добавляем "коробку-ограничитель", чтобы обрезать уходящую в бесконечность область
    LIMIT = 50  # Размер коробки (от -50 до 50 по всем осям). Увеличьте, если область шире.
    box = np.array([
        [1, 0, 0, -LIMIT], [-1, 0, 0, -LIMIT],  # d1 <= LIMIT, -d1 <= LIMIT
        [0, 1, 0, -LIMIT], [0, -1, 0, -LIMIT],  # d2 <= LIMIT, -d2 <= LIMIT
        [0, 0, 1, -LIMIT], [0, 0, -1, -LIMIT]  # d9 <= LIMIT, -d9 <= LIMIT
    ])

    # Объединяем исходные уравнения с искусственными границами
    bounded_halfspaces = np.vstack((halfspaces, box))
    C = bounded_halfspaces[:, :-1]
    d = -bounded_halfspaces[:, -1]

    # ШАГ 3: Ищем внутренний центр с учетом границ
    norm_C = np.linalg.norm(C, axis = 1)
    A_ub = np.hstack((C, norm_C[:, np.newaxis]))
    res = linprog(c = [0, 0, 0, -1], A_ub = A_ub, b_ub = d, bounds = [(None, None)] * 3 + [(0, None)])

    if not res.success:
        print("⚠️ Область решений сплюснута (нулевой объем: плоскость, прямая или точка).")
        print("В этом случае построить 3D-многогранник невозможно. Используйте первый скрипт (scatter).")
    else:
        # ШАГ 4: Вычисляем вершины и строим фигуру
        feasible_point = res.x[:3]
        hs = HalfspaceIntersection(bounded_halfspaces, feasible_point)
        vertices = hs.intersections
        hull = ConvexHull(vertices)

        fig = plt.figure(figsize = (10, 8))
        ax = fig.add_subplot(111, projection = '3d')

        # Собираем и рисуем грани
        faces = [vertices[simplex] for simplex in hull.simplices]
        poly3d = Poly3DCollection(faces, alpha = 0.5, edgecolor = 'black', facecolor = 'orange', linewidths = 1.5)
        ax.add_collection3d(poly3d)

        # Рисуем вершины
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], color = 'red', s = 40, zorder = 5)

        ax.set_xlim([-LIMIT, LIMIT])
        ax.set_ylim([-LIMIT, LIMIT])
        ax.set_zlim([-LIMIT, LIMIT])

        ax.set_xlabel('δ1')
        ax.set_ylabel('δ2')
        ax.set_zlabel('δ9')
        ax.set_title(f'Область решений (ограничена кубом ±{LIMIT})')

        # Порог округления для вычислений с плавающей точкой
        tolerance = 1e-5

        print("\n--- Анализ граней многогранника ---")
        # halfspaces содержит исходные уравнения и границы куба
        for i, eq in enumerate(halfspaces):
            # Коэффициенты [c1, c2, c9] и свободный член b
            C_coeffs = eq[:-1]
            b_val = eq[-1]

            # Ищем вершины, которые лежат ровно на этой плоскости (результат уравнения равен 0)
            points_on_plane = []
            for v_idx, v in enumerate(vertices):
                val = np.dot(C_coeffs, v) + b_val
                if abs(val) < tolerance:
                    points_on_plane.append(v_idx + 1)  # +1 для нумерации с 1, а не с 0

            # Если на плоскости лежит 3 или более вершин, она образует полноценную грань
            if len(points_on_plane) >= 3:
                if i < 6:
                    print(f"Исходное уравнение {i + 1} образует грань. На ней лежат вершины: {points_on_plane}")
                else:
                    print(f"Искусственная граница куба образует грань. На ней лежат вершины: {points_on_plane}")

        plt.show()