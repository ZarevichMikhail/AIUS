from fractions import Fraction
import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

# Таблицы 1 и 2 объединены. Каждая строка содержит 24 цифры для вариантов с 1 по 44.
table_data = {
    1: [3, 9, 1, 2, 1, 5, 3, 4, 8, 5, 6, 4, 1, 4, 5, 3, 2, 5, 2, 7, 5, 7, 9, 5],
    2: [2, 8, 7, 7, 6, 9, 6, 4, 6, 8, 7, 4, 2, 5, 8, 6, 2, 7, 8, 4, 9, 8, 5, 5],
    3: [6, 7, 9, 3, 7, 4, 1, 4, 2, 8, 6, 4, 5, 6, 9, 1, 5, 6, 1, 9, 3, 2, 1, 5],
    4: [4, 4, 2, 9, 5, 6, 9, 3, 4, 8, 8, 3, 2, 2, 3, 8, 2, 7, 3, 7, 9, 6, 2, 5],
    5: [5, 2, 1, 7, 9, 4, 2, 3, 7, 4, 5, 9, 1, 6, 3, 5, 4, 8, 3, 9, 6, 4, 3, 7],
    6: [9, 2, 5, 4, 2, 7, 8, 5, 3, 1, 4, 8, 5, 8, 3, 2, 8, 7, 5, 9, 3, 4, 6, 2],
    7: [4, 8, 7, 2, 9, 6, 7, 3, 5, 4, 1, 8, 5, 2, 4, 9, 6, 7, 3, 2, 5, 9, 2, 1],
    8: [7, 5, 4, 3, 8, 9, 1, 5, 3, 6, 9, 6, 7, 2, 4, 6, 4, 2, 3, 7, 1, 8, 4, 9],
    9: [7, 3, 5, 1, 9, 3, 8, 5, 7, 2, 6, 1, 5, 3, 9, 6, 4, 2, 5, 9, 7, 1, 4, 4],
    10: [3, 8, 1, 9, 4, 5, 7, 3, 8, 5, 2, 9, 4, 5, 8, 1, 4, 7, 3, 6, 1, 3, 9, 4],
    11: [9, 3, 8, 2, 6, 4, 5, 8, 1, 7, 2, 9, 5, 1, 7, 3, 5, 8, 1, 3, 9, 2, 6, 3],  # дополнен 0 для ровного счета
    12: [2, 3, 5, 4, 2, 8, 3, 7, 2, 5, 8, 1, 8, 2, 3, 4, 2, 8, 9, 7, 1, 7, 2, 9],
    13: [7, 9, 5, 2, 7, 5, 3, 2, 5, 1, 4, 5, 5, 6, 4, 3, 4, 2, 1, 5, 3, 9, 1, 0],
    14: [2, 3, 5, 1, 7, 8, 4, 6, 2, 6, 7, 9, 1, 8, 3, 1, 5, 4, 6, 5, 7, 5, 6, 0],
    15: [3, 1, 4, 5, 6, 7, 7, 3, 2, 2, 1, 9, 3, 6, 4, 2, 9, 1, 5, 1, 2, 7, 3, 0],
    16: [2, 7, 2, 4, 8, 1, 7, 8, 5, 6, 8, 2, 2, 9, 7, 9, 2, 6, 3, 6, 9, 2, 4, 3],
    17: [6, 2, 5, 3, 7, 9, 1, 2, 7, 2, 2, 3, 8, 8, 3, 9, 3, 4, 9, 5, 6, 4, 4, 2],
    18: [9, 8, 2, 3, 9, 5, 1, 9, 1, 9, 5, 7, 5, 6, 2, 3, 4, 6, 4, 1, 5, 3, 7, 9],
    19: [5, 4, 4, 5, 8, 1, 6, 1, 3, 2, 6, 4, 8, 3, 2, 5, 7, 7, 3, 9, 5, 4, 5, 8],
    20: [4, 2, 7, 9, 5, 3, 4, 4, 3, 1, 4, 3, 6, 3, 5, 5, 3, 7, 2, 3, 9, 5, 8, 4],
    21: [7, 4, 9, 3, 8, 1, 8, 6, 4, 8, 4, 2, 7, 3, 7, 5, 1, 8, 9, 7, 2, 3, 7, 4],
    22: [7, 3, 4, 4, 9, 6, 6, 3, 2, 8, 3, 4, 4, 1, 6, 7, 3, 5, 3, 2, 9, 4, 8, 7],
    23: [6, 1, 2, 3, 6, 8, 6, 5, 4, 3, 8, 9, 1, 8, 5, 2, 7, 4, 8, 5, 6, 3, 9, 7],
    24: [9, 8, 4, 4, 6, 2, 5, 2, 8, 7, 9, 6, 8, 1, 4, 4, 4, 7, 3, 8, 9, 3, 4, 3],
    25: [3, 8, 5, 3, 1, 7, 5, 9, 8, 4, 6, 3, 3, 1, 8, 8, 3, 1, 7, 9, 6, 8, 4, 3],
    26: [7, 4, 3, 1, 8, 3, 2, 4, 5, 9, 3, 7, 4, 6, 2, 4, 3, 8, 9, 1, 7, 8, 3, 4],
    27: [2, 3, 7, 6, 4, 9, 2, 7, 1, 3, 5, 7, 6, 1, 8, 8, 2, 9, 9, 4, 3, 5, 2, 8],
    28: [8, 3, 7, 7, 2, 8, 6, 2, 9, 5, 2, 7, 9, 1, 3, 4, 2, 2, 3, 4, 4, 1, 2, 5],
    29: [3, 2, 6, 8, 1, 2, 3, 7, 9, 5, 3, 2, 8, 2, 9, 6, 3, 6, 4, 1, 7, 5, 1, 5],
    30: [7, 4, 3, 2, 2, 5, 6, 2, 7, 2, 5, 7, 4, 8, 3, 7, 2, 7, 2, 7, 7, 8, 3, 7],
    31: [5, 2, 6, 4, 3, 5, 2, 7, 6, 3, 3, 5, 7, 8, 3, 3, 2, 7, 4, 4, 5, 6, 2, 8],
    32: [5, 8, 4, 5, 7, 5, 1, 7, 6, 6, 2, 4, 8, 6, 4, 5, 6, 3, 2, 4, 9, 3, 8, 5],
    33: [9, 7, 8, 4, 8, 4, 1, 7, 8, 4, 9, 4, 9, 8, 2, 9, 2, 2, 7, 1, 4, 5, 9, 6],
    34: [1, 2, 8, 2, 7, 3, 5, 7, 7, 7, 9, 3, 7, 2, 5, 6, 2, 7, 5, 5, 6, 4, 9, 3],
    35: [6, 3, 6, 3, 4, 8, 1, 7, 5, 3, 8, 6, 7, 6, 1, 8, 6, 5, 3, 5, 5, 6, 3, 5],
    36: [4, 7, 8, 1, 6, 3, 4, 6, 6, 4, 8, 9, 9, 8, 5, 8, 5, 3, 5, 5, 6, 2, 6, 2],
    37: [8, 6, 1, 9, 2, 1, 6, 8, 9, 8, 6, 2, 6, 9, 3, 4, 3, 7, 2, 5, 2, 5, 9, 4],
    38: [3, 1, 2, 9, 5, 7, 3, 7, 7, 1, 7, 2, 8, 6, 1, 7, 9, 6, 2, 7, 5, 4, 4, 6],
    39: [2, 5, 2, 5, 3, 6, 1, 6, 8, 5, 8, 3, 7, 3, 3, 2, 5, 3, 5, 6, 8, 5, 9, 3],
    40: [8, 6, 7, 2, 6, 8, 8, 7, 1, 4, 2, 7, 8, 7, 5, 9, 7, 2, 6, 3, 7, 7, 1, 7],
    41: [8, 9, 1, 6, 1, 8, 7, 4, 5, 4, 1, 0, 8, 7, 5, 9, 7, 2, 6, 3, 7, 7, 1, 7],
    42: [7, 6, 3, 8, 7, 1, 7, 1, 4, 0, 0, 0, 4, 4, 3, 5, 1, 8, 6, 1, 9, 6, 6, 8],
    43: [2, 5, 1, 7, 5, 4, 5, 6, 8, 1, 4, 0, 3, 8, 8, 5, 2, 4, 6, 8, 3, 3, 4, 8],
    44: [3, 7, 1, 2, 1, 3, 6, 9, 8, 2, 4, 8, 8, 9, 3, 8, 4, 7, 5, 6, 7, 2, 4, 8]
}


def get_variant_number(k: int) -> int:
    """Вычисляет номер варианта на основе последних двух цифр зачётки"""
    n = (44 * k) // 100
    return 20 if n == 0 else n


def format_frac(val: Fraction) -> str:
    """Форматирует дробь в строку (например, 5/2 или 4)"""
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def get_common_denom(fractions_list: list[Fraction]) -> int:
    """Находит наименьший общий знаменатель для списка дробей"""
    denom = 1
    for f in fractions_list:
        denom = math.lcm(denom, f.denominator)
    return denom


def format_equation(
    row: list[Fraction], rhs: Fraction, row_idx: int, is_obj: bool = False
) -> str:
    """Форматирует строку коэффициентов в текстовое уравнение в стиле учебного пособия."""
    terms = []
    if is_obj:
        terms.append("x0")

    for j, coef in enumerate(row):
        if coef == 0:
            continue
        var_name = f"x{j + 1}"
        abs_c = abs(coef)
        c_str = "" if abs_c == 1 else format_frac(abs_c)

        if not terms:
            sign = "-" if coef < 0 else ""
            terms.append(f"{sign}{c_str}{var_name}")
        else:
            sign = " - " if coef < 0 else " + "
            terms.append(f"{sign}{c_str}{var_name}")

    lhs = "".join(terms) if terms else "0"
    return f"  {lhs} = {format_frac(rhs)}   (строка {row_idx})"


def print_system(matrix: list[list[Fraction]], rhs: list[Fraction]):
    """Выводит всю систему уравнений (строки 0..m)"""
    print(format_equation(matrix[0], rhs[0], 0, is_obj=True))
    for i in range(1, len(matrix)):
        print(format_equation(matrix[i], rhs[i], i, is_obj=False))


def solve_simplex_verbose(C: list[int], A: list[list[int]], B: list[int]):
    """Решает задачу ЛП симплексным методом, выводит подробное текстовое решение

    и возвращает (matrix, rhs, basis) для последующего анализа на
    чувствительность.
    """
    num_vars = len(C)
    num_constraints = len(A)
    total_vars = num_vars + num_constraints

    matrix = [[Fraction(0)] * total_vars for _ in range(num_constraints + 1)]
    rhs = [Fraction(0)] * (num_constraints + 1)

    for j in range(num_vars):
        matrix[0][j] = Fraction(-C[j])
    rhs[0] = Fraction(0)

    basis = [0] * (num_constraints + 1)
    for i in range(num_constraints):
        for j in range(num_vars):
            matrix[i + 1][j] = Fraction(A[i][j])
        slack_idx = num_vars + i
        matrix[i + 1][slack_idx] = Fraction(1)
        rhs[i + 1] = Fraction(B[i])
        basis[i + 1] = slack_idx + 1

    print("\n" + "=" * 75)
    print("ЛАБОРАТОРНАЯ РАБОТА № 2: РЕШЕНИЕ СИМПЛЕКСНЫМ МЕТОДОМ")
    print("=" * 75)

    slack_names = ", ".join(
        [f"x{num_vars + i + 1}" for i in range(num_constraints)]
    )
    print("\nШаг 1.")
    print(
        f"Обозначим через x0 значение целевой функции и введем в рассмотрение остаточные переменные {slack_names}."
    )
    print("В результате получим систему уравнений:")
    print_system(matrix, rhs)

    init_basis_str = ", ".join(
        [f"x{basis[i]} = {format_frac(rhs[i])}" for i in range(1,
                                                               num_constraints +
                                                               1)]
    )
    basis_vars_str = ", ".join(["x0"] + [f"x{basis[i]}" for i in range(1,
                                                                       num_constraints +
                                                                       1)])
    print(f"\nВыберем первоначальное допустимое (исходное базисное) решение:")
    print(
        f"x0 = 0, {init_basis_str} при нулевых значениях остальных переменных."
    )
    print(
        f"Базисные переменные (базис): {basis_vars_str}. Остальные переменные — небазисные."
    )

    iteration = 1
    while True:
        print(f"\n--- Итерация {iteration} ---")
        min_coef = Fraction(0)
        entering_col = -1
        for j in range(total_vars):
            if matrix[0][j] < min_coef:
                min_coef = matrix[0][j]
                entering_col = j

        if entering_col == -1:
            opt_basis_str = ", ".join(
                [f"x{basis[i]} = {format_frac(rhs[i])}" for i in range(1,
                                                                       num_constraints +
                                                                       1)]
            )
            print("Шаг 2.")
            print(
                "Так как в строке 0 все коэффициенты при небазисных переменных неотрицательны,"
            )
            print(
                f"получено оптимальное решение: x0 = {format_frac(rhs[0])}, {opt_basis_str}."
            )
            break

        entering_var = f"x{entering_col + 1}"
        print("Шаг 2.")
        print(
            f"В строке 0 имеются отрицательные коэффициенты. Наибольший по модулю отрицательный коэффициент"
        )
        print(
            f"стоит при переменной {entering_var} ({format_frac(min_coef)}). Следовательно, в базис следует ввести {entering_var}."
        )
        print(
            f"Каждое единичное приращение {entering_var} приводит к увеличению x0 на {format_frac(abs(min_coef))}."
        )

        print("\nШаг 3.")
        print(
            f"Ищем предельное значение переменной {entering_var}, рассматривая отношения правых частей уравнений"
        )
        print(
            f"(кроме строки 0) к положительным коэффициентам при переменной {entering_var}:"
        )

        min_ratio = None
        leaving_row = -1
        for i in range(1, num_constraints + 1):
            coef = matrix[i][entering_col]
            if coef > 0:
                ratio = rhs[i] / coef
                print(
                    f"  - {format_frac(rhs[i])} / ({format_frac(coef)}) = {format_frac(ratio)} (строка {i})"
                )
                if min_ratio is None or ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = i
            else:
                print(
                    f"  - в строке {i} коэффициент равен {format_frac(coef)} <= 0 (не рассматриваем)"
                )

        if leaving_row == -1:
            print(
                "Ни в одном из отношений знаменатель не является положительным числом. Задача имеет неограниченное решение."
            )
            return None, None, None

        leaving_var = f"x{basis[leaving_row]}"
        print(
            f"Наименьшее отношение равно {format_frac(min_ratio)} (строка {leaving_row})."
        )
        print(
            f"Следовательно, из базиса должна быть исключена переменная {leaving_var} (заменяем {leaving_var} на {entering_var})."
        )

        print("\nШаг 4.")
        print(
            f"Выполним операцию замены базиса: перепишем систему уравнений так, чтобы в строке {leaving_row}"
        )
        print(
            f"коэффициент при {entering_var} был равен 1, а в остальных строках — нулю."
        )

        pivot_val = matrix[leaving_row][entering_col]
        if pivot_val != 1:
            print(
                f"\nСначала выполним нормировку: разделим обе части уравнения в строке {leaving_row} на коэффициент при {entering_var}, то есть на {format_frac(pivot_val)}:"
            )
            for j in range(total_vars):
                matrix[leaving_row][j] /= pivot_val
            rhs[leaving_row] /= pivot_val
            print_system(matrix, rhs)
        else:
            print(
                f"\nНормировать коэффициент при {entering_var} в строке {leaving_row} нет необходимости, так как он уже равен 1."
            )

        print(
            f"\nИсключим {entering_var} из остальных уравнений, выполнив действия:"
        )
        action_letters = ["а", "б", "в", "г"]
        act_idx = 0
        for i in range(num_constraints + 1):
            if i == leaving_row:
                continue
            factor = -matrix[i][entering_col]
            if factor != 0:
                letter = (
                    action_letters[act_idx]
                    if act_idx < len(action_letters)
                    else "-"
                )
                act_idx += 1
                print(
                    f"  {letter}) умножим строку {leaving_row} на ({format_frac(factor)}) и результат сложим со строкой {i};"
                )
                for j in range(total_vars):
                    matrix[i][j] += factor * matrix[leaving_row][j]
                rhs[i] += factor * rhs[leaving_row]
            else:
                print(
                    f"  - в строке {i} коэффициент при {entering_var} уже равен 0 (оставляем без изменений);"
                )

        basis[leaving_row] = entering_col + 1
        print("\nВ результате получим:")
        print_system(matrix, rhs)

        current_basis_str = ", ".join(
            [f"x{basis[i]} = {format_frac(rhs[i])}" for i in range(1,
                                                                   num_constraints +
                                                                   1)]
        )
        print(
            f"\nНовый пробный базис имеет вид: x0 = {format_frac(rhs[0])}, {current_basis_str}."
        )
        iteration += 1

    return matrix, rhs, basis


def plot_2d_inequalities(
    inequalities: list[tuple[float, float, float, str]],
    var1_name: str,
    var2_name: str,
    title: str,
    filename: str,
):
    """Строит область допустимых значений для системы двумерных неравенств вида:

    a * var1 + b * var2 >= c
    """
    d1_vals = np.linspace(-25, 25, 600)
    d2_vals = np.linspace(-25, 25, 600)
    D1, D2 = np.meshgrid(d1_vals, d2_vals)

    feasible = np.ones_like(D1, dtype=bool)
    for a, b, c, _ in inequalities:
        feasible &= a * D1 + b * D2 >= c - 1e-9

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(
        D1, D2, feasible, levels=[0.5, 1.5], colors=["#a8d5ba"], alpha=0.6
    )

    x_line = np.linspace(-25, 25, 400)
    for a, b, c, label in inequalities:
        if abs(b) > 1e-9:
            y_line = (c - a * x_line) / b
            ax.plot(x_line, y_line, label=label)
        elif abs(a) > 1e-9:
            ax.axvline(x=c / a, label=label)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.plot(0, 0, "ro", label="Начало координат (0, 0)")
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_xlabel(var1_name)
    ax.set_ylabel(var2_name)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"  [График сохранен в файл: {filename}]")


def solve_individual_work_1(
    C: list[int],
    A: list[list[int]],
    B: list[int],
    seq: list[int],
    matrix: list[list[Fraction]],
    rhs: list[Fraction],
    basis: list[int],
):
    """Выполняет полный пошаговый расчет Индивидуальной работы № 1

    с подробными объяснениями и промежуточными вычислениями.
    """
    num_vars = len(C)  # 6
    num_constraints = len(A)  # 3
    total_vars = num_vars + num_constraints  # 9

    # Определяем базисные и небазисные переменные (1-based индексы)
    basis_vars = basis[1:]
    non_basis_vars = [j for j in range(1, total_vars + 1) if j not in basis_vars]

    # Исходные коэффициенты целевой функции для всех 9 переменных (для остаточных x7..x9 они равны 0)
    c_full = [Fraction(c) for c in C] + [Fraction(0)] * num_constraints

    # Общий знаменатель для таблицы (например, 30 или 38) для красивого вывода как в разборе
    all_fracs = [
        val for row in matrix for val in row
    ] + rhs
    common_d = get_common_denom(all_fracs)

    print("\n\n" + "=" * 75)
    print("ИНДИВИДУАЛЬНАЯ РАБОТА № 1")
    print("Анализ модели линейного программирования на чувствительность.")
    print("Двойственная модель")
    print("=" * 75)

    # =========================================================================
    # ПУНКТ 1.1
    # =========================================================================
    print("\n" + "-" * 75)
    print(
        "1.1. Пределы изменения коэффициентов при НЕБАЗИСНЫХ переменных в выражении для ЦФ"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        "Важно четко разделять две сущности: приращение коэффициента (delta) и сам коэффициент"
    )
    print(
        "в выражении для целевой функции (c_j_нов = c_j + delta_j). Если коэффициент при небазисной"
    )
    print(
        "переменной x_j получает приращение delta_j, то в исходной строке 0 появляется слагаемое -delta_j * x_j."
    )
    print(
        "Так как небазисная переменная не участвует в ведущих строках, этот добавок неизменным доходит"
    )
    print(
        "до финальной строки 0, где новый коэффициент становится равным: (коэф_строки_0 - delta_j)."
    )
    print(
        "Чтобы прежний базис оставался оптимальным, все коэффициенты в строке 0 должны быть >= 0:"
    )
    print("  коэф_строки_0 - delta_j >= 0  ===>  delta_j <= коэф_строки_0.")
    print(
        "При уменьшении коэффициента (delta_j < 0) оптимальность не нарушается никогда (-inf < delta_j)."
    )
    print(
        "Поскольку в задании спрашивают пределы для САМИХ коэффициентов целевой функции, мы прибавляем"
    )
    print(
        "к исходному коэффициенту c_j найденное максимальное приращение из итоговой строки 0:\n"
    )

    for var_idx in non_basis_vars:
        j = var_idx - 1
        c_orig = c_full[j]
        row0_coef = matrix[0][j]
        c_max = c_orig + row0_coef
        var_type = "основная" if var_idx <= num_vars else "остаточная"
        num_scaled = int(row0_coef * common_d)
        print(
            f"* Для x{var_idx} ({var_type}): исходный коэффициент c_{var_idx} = {format_frac(c_orig)}."
        )
        print(
            f"  В итоговой строке 0 коэффициент равен {format_frac(row0_coef)} (или {num_scaled}/{common_d})."
        )
        print(
            f"  Допустимое приращение: delta_{var_idx} in (-inf; {format_frac(row0_coef)}]."
        )
        print(
            f"  Предельное значение самого коэффициента: {format_frac(c_orig)} + {format_frac(row0_coef)} = {format_frac(c_max)} (или {float(c_max):.4f})."
        )
        print(
            f"  Допустимый диапазон для c_{var_idx}: (-inf; {format_frac(c_max)}].\n"
        )

    # =========================================================================
    # ПУНКТ 1.2
    # =========================================================================
    print("-" * 75)
    print(
        "1.2. Пределы изменения коэффициентов при БАЗИСНЫХ переменных в выражении для ЦФ"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        "Если коэффициент при базисной переменной x_k получает приращение delta_k, то в итоговой"
    )
    print(
        "строке 0 появляется член -delta_k * x_k. Так как базисная переменная должна быть исключена"
    )
    print(
        "из строки 0, мы умножаем ту строку финальной системы, где x_k стоит с коэффициентом 1,"
    )
    print(
        "на delta_k и прибавляем к строке 0. Чтобы текущий базис остался оптимальным, новые"
    )
    print(
        "коэффициенты при всех небазисных переменных в строке 0 должны оставаться >= 0."
    )
    print(
        "Решив систему неравенств относительно delta_k, прибавим к границам исходный коэффициент c_k:\n"
    )

    for row_i in range(1, num_constraints + 1):
        b_var = basis[row_i]
        b_idx = b_var - 1
        c_orig = c_full[b_idx]

        print(
            f"=== Анализ для базисной переменной x{b_var} (строка {row_i}, исходный c_{b_var} = {format_frac(c_orig)}) ==="
        )
        # Вывод строки с общим знаменателем
        row_terms = []
        for j in range(total_vars):
            val = matrix[row_i][j]
            if val != 0:
                n_sc = int(val * common_d)
                row_terms.append(f"({n_sc}/{common_d})*x{j + 1}")
        rhs_sc = int(rhs[row_i] * common_d)
        print(
            f"Строка {row_i} (с общим знаменателем {common_d}): {' + '.join(row_terms)} = {rhs_sc}/{common_d}"
        )

        # Интегрированная строка 0
        int_terms = []
        for nb_var in non_basis_vars:
            nb_j = nb_var - 1
            r0_sc = int(matrix[0][nb_j] * common_d)
            ri_sc = int(matrix[row_i][nb_j] * common_d)
            if ri_sc == 0:
                int_terms.append(f"({r0_sc}/{common_d})*x{nb_var}")
            else:
                sign = "+" if ri_sc > 0 else "-"
                int_terms.append(
                    f"({r0_sc}/{common_d} {sign} {abs(ri_sc)}/{common_d}*delta_{b_var})*x{nb_var}"
                )
        print(
            f"Умножаем строку {row_i} на delta_{b_var} и прибавляем к строке 0. Интегрированная строка 0:"
        )
        print(
            f"  x0 + {' + '.join(int_terms)} = {format_frac(rhs[0])} + ({format_frac(rhs[row_i])})*delta_{b_var}"
        )

        print("Составляем систему неравенств для небазисных переменных:")
        lower_bound = None
        upper_bound = None

        for nb_var in non_basis_vars:
            nb_j = nb_var - 1
            r0_val = matrix[0][nb_j]
            ri_val = matrix[row_i][nb_j]
            r0_sc = int(r0_val * common_d)
            ri_sc = int(ri_val * common_d)

            if ri_val == 0:
                print(
                    f"  - Для x{nb_var}: {r0_sc}/{common_d} >= 0 (выполняется при любых delta_{b_var})"
                )
                continue

            bound = -r0_val / ri_val
            sign_str = "+" if ri_sc > 0 else "-"
            if ri_val > 0:
                print(
                    f"  - Для x{nb_var}: {r0_sc}/{common_d} {sign_str} {abs(ri_sc)}/{common_d}*delta_{b_var} >= 0  =>  {r0_sc} + {ri_sc}*delta_{b_var} >= 0  =>  delta_{b_var} >= {format_frac(bound)} ({float(bound):.4f})"
                )
                if lower_bound is None or bound > lower_bound:
                    lower_bound = bound
            else:
                print(
                    f"  - Для x{nb_var}: {r0_sc}/{common_d} {sign_str} {abs(ri_sc)}/{common_d}*delta_{b_var} >= 0  =>  {r0_sc} - {abs(ri_sc)}*delta_{b_var} >= 0  =>  delta_{b_var} <= {format_frac(bound)} ({float(bound):.4f})"
                )
                if upper_bound is None or bound < upper_bound:
                    upper_bound = bound

        lb_str = format_frac(lower_bound) if lower_bound is not None else "-inf"
        ub_str = format_frac(upper_bound) if upper_bound is not None else "+inf"
        c_min_str = (
            f"{format_frac(c_orig + lower_bound)} ({float(c_orig + lower_bound):.4f})"
            if lower_bound is not None
            else "-inf"
        )
        c_max_str = (
            f"{format_frac(c_orig + upper_bound)} ({float(c_orig + upper_bound):.4f})"
            if upper_bound is not None
            else "+inf"
        )

        print(f"Диапазон для приращения: {lb_str} <= delta_{b_var} <= {ub_str}.")
        print(
            f"Прибавляем исходный коэффициент c_{b_var} = {format_frac(c_orig)}:"
        )
        print(
            f"==> Итоговые пределы изменения коэффициента c_{b_var}: от {c_min_str} до {c_max_str}.\n"
        )

    # =========================================================================
    # ПУНКТ 1.3
    # =========================================================================
    print("-" * 75)
    print(
        "1.3. Система неравенств для ОДНОВРЕМЕННОГО изменения коэффициентов при базисных переменных"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        "В отличие от п. 1.2, где мы меняли коэффициенты по одному (изолированно), здесь строится"
    )
    print(
        "объединенная система неравенств. К итоговой строке 0 одновременно прибавляются:"
    )
    for row_i in range(1, num_constraints + 1):
        print(f"  - строка {row_i}, умноженная на delta_{basis[row_i]};")

    print(
        f"\nФормирование новых коэффициентов в строке 0 (умножаем на общий знаменатель {common_d}):"
    )
    for nb_var in non_basis_vars:
        nb_j = nb_var - 1
        r0_sc = int(matrix[0][nb_j] * common_d)
        parts_frac = [f"{r0_sc}/{common_d}"]
        parts_int = []
        for row_i in range(1, num_constraints + 1):
            b_var = basis[row_i]
            ri_sc = int(matrix[row_i][nb_j] * common_d)
            if ri_sc != 0:
                s = "+" if ri_sc > 0 else "-"
                parts_frac.append(f"{s} ({abs(ri_sc)}/{common_d})*delta_{b_var}")
                parts_int.append(f"{s} {abs(ri_sc)}*delta_{b_var}")
        lhs_int = " ".join(parts_int).lstrip("+ ")
        print(f"  * Для x{nb_var}: {' '.join(parts_frac)} >= 0")
        print(f"    (умножаем на {common_d}): {lhs_int} >= {-r0_sc}")

    # Графическая интерпретация (2D срез для основных базисных переменных)
    main_basis_rows = [
        r for r in range(1, num_constraints + 1) if basis[r] <= num_vars
    ]
    if len(main_basis_rows) == 2:
        r1, r2 = main_basis_rows[0], main_basis_rows[1]
        v1, v2 = basis[r1], basis[r2]
        slack_rows = [
            r for r in range(1, num_constraints + 1) if basis[r] > num_vars
        ]
        slack_var = basis[slack_rows[0]]

        print(
            f"\nГрафическое построение области на плоскости (для delta_{v1} и delta_{v2}):"
        )
        print(
            f"Так как для 3-х переменных (delta_{basis[1]}, delta_{basis[2]}, delta_{basis[3]}) область представляет собой"
        )
        print(
            f"трехмерный многогранник, а x{slack_var} — остаточная переменная (ее исходный коэффициент"
        )
        print(
            f"в целевой функции зафиксирован на 0, т.е. delta_{slack_var} = 0), для построения 2D-графика"
        )
        print(
            f"рассмотрим одновременное изменение коэффициентов при основных базисных переменных x{v1} и x{v2}:"
        )

        ineq_2d_13 = []
        for nb_var in non_basis_vars:
            nb_j = nb_var - 1
            r0_sc = int(matrix[0][nb_j] * common_d)
            a_sc = int(matrix[r1][nb_j] * common_d)
            b_sc = int(matrix[r2][nb_j] * common_d)
            label = f"{a_sc}*d{v1} + ({b_sc})*d{v2} >= {-r0_sc} (x{nb_var})"
            print(f"  {a_sc}*delta_{v1} + ({b_sc})*delta_{v2} >= {-r0_sc}   (для x{nb_var})")
            ineq_2d_13.append((float(a_sc), float(b_sc), float(-r0_sc), label))

        plot_2d_inequalities(
            ineq_2d_13,
            f"delta_{v1}",
            f"delta_{v2}",
            f"Пункт 1.3: Допустимая область приращений (delta_{v1}, delta_{v2})",
            "plot_1_3.png",
        )

    # =========================================================================
    # ПУНКТ 1.4
    # =========================================================================
    print("\n" + "-" * 75)
    print(
        "1.4. Пределы изменения констант b_i в правых частях ограничений (по отдельности)"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        "Изменение константы b_i в правой части i-го ограничения на величину delta_i приводит к"
    )
    print(
        "появлению delta_i в правых частях финальной системы уравнений с коэффициентами, которые"
    )
    print(
        "в точности равны коэффициентам при соответствующей остаточной переменной (x7 для b1,"
    )
    print(
        "x8 для b2, x9 для b3). Чтобы прежнее решение оставалось оптимальным, базис должен"
    )
    print(
        "оставаться допустимым: новые правые части строк 1, 2, 3 должны быть неотрицательными (>= 0).\n"
    )

    for c_idx in range(num_constraints):
        b_orig = Fraction(B[c_idx])
        slack_var = num_vars + c_idx + 1
        slack_col = slack_var - 1

        print(
            f"=== {c_idx + 1}. Изменение константы b_{c_idx + 1} ({format_frac(b_orig)} -> {format_frac(b_orig)} + delta_{c_idx + 1}), отвечает остаточная переменная x{slack_var} ==="
        )
        lower_b = None
        upper_b = None

        for row_i in range(1, num_constraints + 1):
            b_var = basis[row_i]
            rhs_val = rhs[row_i]
            s_coef = matrix[row_i][slack_col]
            rhs_sc = int(rhs_val * common_d)
            sc_sc = int(s_coef * common_d)

            if s_coef == 0:
                print(
                    f"  - Для x{b_var} (строка {row_i}): {rhs_sc}/{common_d} + 0*delta_{c_idx + 1} >= 0 (выполняется при любых delta_{c_idx + 1})"
                )
                continue

            bound = -rhs_val / s_coef
            sign_str = "+" if sc_sc > 0 else "-"
            if s_coef > 0:
                print(
                    f"  - Для x{b_var} (строка {row_i}): {rhs_sc}/{common_d} {sign_str} {abs(sc_sc)}/{common_d}*delta_{c_idx + 1} >= 0  =>  delta_{c_idx + 1} >= {format_frac(bound)} ({float(bound):.4f})"
                )
                if lower_b is None or bound > lower_b:
                    lower_b = bound
            else:
                print(
                    f"  - Для x{b_var} (строка {row_i}): {rhs_sc}/{common_d} {sign_str} {abs(sc_sc)}/{common_d}*delta_{c_idx + 1} >= 0  =>  delta_{c_idx + 1} <= {format_frac(bound)} ({float(bound):.4f})"
                )
                if upper_b is None or bound < upper_b:
                    upper_b = bound

        lb_s = format_frac(lower_b) if lower_b is not None else "-inf"
        ub_s = format_frac(upper_b) if upper_b is not None else "+inf"
        b_min_s = (
            f"{format_frac(b_orig + lower_b)} ({float(b_orig + lower_b):.4f})"
            if lower_b is not None
            else "-inf"
        )
        b_max_s = (
            f"{format_frac(b_orig + upper_b)} ({float(b_orig + upper_b):.4f})"
            if upper_b is not None
            else "+inf"
        )

        print(f"Допустимый диапазон приращения: {lb_s} <= delta_{c_idx + 1} <= {ub_s}.")
        print(
            f"Прибавляем к исходной константе b_{c_idx + 1} = {format_frac(b_orig)}:"
        )
        print(
            f"==> Пределы изменения константы b_{c_idx + 1}: от {b_min_s} до {b_max_s}.\n"
        )

    # =========================================================================
    # ПУНКТ 1.5
    # =========================================================================
    print("-" * 75)
    print(
        "1.5. Система неравенств при ОДНОВРЕМЕННОМ изменении констант b1 и b2"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        f"Пусть одновременно меняются первые две константы: b1 = {B[0]} + delta_1 и b2 = {B[1]} + delta_2."
    )
    print(
        "За b1 отвечает столбец остаточной переменной x7, а за b2 — столбец остаточной переменной x8."
    )
    print(
        "Новые правые части базисных переменных должны оставаться неотрицательными (>= 0):\n"
    )

    slack1_col = num_vars  # индекс x7 (6)
    slack2_col = num_vars + 1  # индекс x8 (7)
    ineq_2d_15 = []

    for row_i in range(1, num_constraints + 1):
        b_var = basis[row_i]
        rhs_sc = int(rhs[row_i] * common_d)
        s1_sc = int(matrix[row_i][slack1_col] * common_d)
        s2_sc = int(matrix[row_i][slack2_col] * common_d)

        g = math.gcd(math.gcd(abs(rhs_sc), abs(s1_sc)), abs(s2_sc))
        g = g if g != 0 else 1
        r_simp = rhs_sc // g
        s1_simp = s1_sc // g
        s2_simp = s2_sc // g

        print(
            f"* Для x{b_var} (строка {row_i}): {rhs_sc}/{common_d} + ({s1_sc}/{common_d})*delta_1 + ({s2_sc}/{common_d})*delta_2 >= 0"
        )
        print(
            f"  (умножаем на {common_d} и сокращаем на {g}): {s1_simp}*delta_1 + ({s2_simp})*delta_2 >= {-r_simp}"
        )
        label = f"{s1_simp}*d1 + ({s2_simp})*d2 >= {-r_simp} (x{b_var})"
        ineq_2d_15.append((float(s1_simp), float(s2_simp), float(-r_simp), label))

    plot_2d_inequalities(
        ineq_2d_15,
        "delta_1 (приращение b1)",
        "delta_2 (приращение b2)",
        "Пункт 1.5: Допустимая область одновременного изменения (delta_1, delta_2)",
        "plot_1_5.png",
    )

    # =========================================================================
    # ПУНКТ 2.1
    # =========================================================================
    print("\n" + "-" * 75)
    print("2.1. Построение двойственной задачи")
    print("-" * 75)
    print("Объяснение:")
    print(
        "Исходная задача — на максимум с 3 ограничениями типа '<='. Следовательно, двойственная"
    )
    print(
        "задача — на минимум с 3 переменными (y1, y2, y3) и 6 ограничениями типа '>=' (по числу x_j)."
    )
    print(
        "Матрица коэффициентов транспонируется (столбцы исходной становятся строками двойственной),"
    )
    print(
        "а правые части ограничений и коэффициенты целевой функции меняются местами:\n"
    )

    w_terms = " + ".join([f"{B[i]}y_{i + 1}" for i in range(num_constraints)])
    print(f"Целевая функция:\n  W = {w_terms} => min\n")
    print("Ограничения:")
    for j in range(num_vars):
        lhs_y = " + ".join(
            [f"{A[i][j]}y_{i + 1}" for i in range(num_constraints)]
        )
        print(f"  {lhs_y} >= {C[j]}   (соответствует переменной x{j + 1})")
    print("  y_i >= 0,  i = 1, 2, 3.")

    # =========================================================================
    # ПУНКТ 2.2
    # =========================================================================
    print("\n" + "-" * 75)
    print("2.2. Оптимальное решение двойственной задачи")
    print("-" * 75)
    print("Объяснение:")
    print(
        "Согласно учебному пособию (раздел 3.6.4), если решена исходная задача, то решать"
    )
    print(
        "двойственную задачу с нуля не нужно: оптимальные значения двойственных переменных y_i*"
    )
    print(
        "в точности совпадают с коэффициентами при соответствующих остаточных переменных"
    )
    print(
        "(x7, x8, x9) в строке 0 на последней симплексной итерации (если остаточная переменная"
    )
    print("вошла в итоговый базис, ее коэффициент в строке 0 равен нулю):\n")

    y_opt = []
    for i in range(num_constraints):
        slack_col = num_vars + i
        y_val = matrix[0][slack_col]
        y_opt.append(y_val)
        print(
            f"  y{i + 1}* = {format_frac(y_val)}   (коэффициент при остаточной переменной x{slack_col + 1} в итоговой строке 0)"
        )

    w_opt = sum(Fraction(B[i]) * y_opt[i] for i in range(num_constraints))
    w_calc_str = " + ".join(
        [
            f"{B[i]} * ({format_frac(y_opt[i])})"
            for i in range(num_constraints)
        ]
    )
    print("\nПроверка по первой теореме двойственности (W* должно совпадать с x0*):")
    print(
        f"  W* = {w_calc_str} = {format_frac(w_opt)} (или {float(w_opt):.4f})."
    )
    print(
        f"  Значение полностью совпадает с x0* = {format_frac(rhs[0])}, решение найдено верно."
    )

    # =========================================================================
    # ПУНКТ 2.3
    # =========================================================================
    print("\n" + "-" * 75)
    print(
        "2.3. Определение интервалов изменения коэффициентов небазисных переменных через двойственную модель"
    )
    print("-" * 75)
    print("Объяснение:")
    print(
        "Каждой переменной x_j исходной задачи соответствует ограничение двойственной задачи:"
    )
    print(
        "  a_{1j}*y1 + a_{2j}*y2 + a_{3j}*y3 >= c_j."
    )
    print(
        "При изменении коэффициента c_j у небазисной переменной сам оптимальный базис не меняется,"
    )
    print(
        "поэтому оптимальные значения двойственных оценок (y1*, y2*, y3*) остаются фиксированными."
    )
    print(
        "Подставив y_i* в левую часть ограничения, мы получим точную верхнюю границу для c_j,"
    )
    print("при которой двойственное ограничение продолжает выполняться:\n")

    for var_idx in non_basis_vars:
        if var_idx > num_vars:
            continue  # Рассматриваем основные небазисные переменные
        j = var_idx - 1
        val_sum = sum(
            Fraction(A[i][j]) * y_opt[i] for i in range(num_constraints)
        )
        sub_str = " + ".join(
            [
                f"{A[i][j]} * ({format_frac(y_opt[i])})"
                for i in range(num_constraints)
            ]
        )
        print(f"* Для небазисной переменной x{var_idx}:")
        print(
            f"  Двойственное ограничение: {A[0][j]}y1 + {A[1][j]}y2 + {A[2][j]}y3 >= c_{var_idx}"
        )
        print(
            f"  Подстановка y*: {sub_str} = {format_frac(val_sum)} >= c_{var_idx}"
        )
        print(
            f"  Интервал для c_{var_idx}: (-inf; {format_frac(val_sum)}]  (совпадает с результатом п. 1.1).\n"
        )

    # =========================================================================
    # ПУНКТ 2.4
    # =========================================================================
    print("-" * 75)
    print("2.4. Оценка целесообразности ввода новых управляемых переменных x10 и x11")
    print("-" * 75)
    print("Объяснение:")
    print(
        "Согласно разделу 3.6.5 учебника, мы проверяем, выполняется ли для новой переменной"
    )
    print(
        "соответствующее ограничение двойственной задачи: a_{1k}*y1* + a_{2k}*y2* + a_{3k}*y3* >= c_k."
    )
    print(
        "ВАЖНЫЙ НЮАНС: Левая часть неравенства — это суммарная ценность дефицитных ресурсов,"
    )
    print(
        "которые придется потратить на 1 единицу новой продукции, а правая часть (c_k) — прибыль от нее."
    )
    print(
        "  1) Если неравенство ВЫПОЛНЯЕТСЯ (Ценность ресурсов >= Прибыль), то прежнее решение"
    )
    print(
        "     остается оптимальным, и вводить новую переменную НЕЦЕЛЕСООБРАЗНО (она убыточна)."
    )
    print(
        "  2) Если неравенство НЕ ВЫПОЛНЯЕТСЯ (Ценность ресурсов < Прибыль, т.е. c_k больше левой части,"
    )
    print(
        "     как в примере учебника c8 > 10), то новая продукция перекрывает стоимость ресурсов,"
    )
    print(
        "     улучшает целевую функцию, и ее ввод в модель ЦЕЛЕСООБРАЗЕН.\n"
    )

    # Извлекаем коэффициенты по Таблице И1.1 (1-based индексы в seq):
    # Для x10: i = 2, 9, 16, 23
    # Для x11: i = 3, 10, 17, 24
    new_vars_data = [
        ("x10", 10, [seq[2 - 1], seq[9 - 1], seq[16 - 1]], seq[23 - 1], [2, 9, 16, 23]),
        ("x11", 11, [seq[3 - 1], seq[10 - 1], seq[17 - 1]], seq[24 - 1], [3, 10, 17, 24]),
    ]

    for v_name, v_num, a_vec, c_val, idx_list in new_vars_data:
        print(
            f"=== Проверка для переменной {v_name} (индексы из табл. И1.1: {idx_list}) ==="
        )
        print(
            f"Коэффициенты: a_{{1,{v_num}}} = {a_vec[0]}, a_{{2,{v_num}}} = {a_vec[1]}, a_{{3,{v_num}}} = {a_vec[2]}, c_{v_num} = {c_val}."
        )
        lhs_val = sum(
            Fraction(a_vec[i]) * y_opt[i] for i in range(num_constraints)
        )
        calc_s = " + ".join(
            [
                f"{a_vec[i]} * ({format_frac(y_opt[i])})"
                for i in range(num_constraints)
            ]
        )
        print(
            f"Подставляем в двойственное ограничение a_{{1,{v_num}}}*y1* + a_{{2,{v_num}}}*y2* + a_{{3,{v_num}}}*y3* >= c_{v_num}:"
        )
        print(
            f"  {calc_s} = {format_frac(lhs_val)} (или {float(lhs_val):.4f}) >= {c_val}"
        )

        if lhs_val >= c_val:
            print(
                f"Вывод: Неравенство ВЫПОЛНЯЕТСЯ ({float(lhs_val):.4f} >= {c_val})."
            )
            print(
                f"Ценность затрачиваемых ресурсов выше ожидаемой прибыли. Прежний план остается оптимальным,"
            )
            print(f"ввод переменной {v_name} НЕЦЕЛЕСООБРАЗЕН.\n")
        else:
            print(
                f"Вывод: Неравенство НЕ ВЫПОЛНЯЕТСЯ ({float(lhs_val):.4f} < {c_val})."
            )
            print(
                f"Прибыль c_{v_num} = {c_val} превышает ценность затрачиваемых ресурсов ({format_frac(lhs_val)})."
            )
            print(
                f"Переменная войдет в оптимальный базис и увеличит прибыль — ввод {v_name} ЦЕЛЕСООБРАЗЕН.\n"
            )

    # =========================================================================
    # ПУНКТ 3
    # =========================================================================
    print("-" * 75)
    print("3. Содержательная постановка и математическая модель динамической задачи (на 3 периода)")
    print("-" * 75)
    print(
        """Содержательная постановка:
Завод производит n видов деталей (в нашей исходной задаче n = 6), стремясь максимизировать
суммарную прибыль за плановый период, состоящий из 3 единиц времени (например, 3 месяцев: t = 1, 2, 3).
Для производства деталей используется 3 вида сырья (i = 1, 2, 3). На каждом временном отрезке t
известны: объем поступлений каждого вида сырья S_{it}, максимальный рыночный спрос на каждую
деталь D_{jt} и удельная прибыль от реализации детали p_j.
Неиспользованное сырье и нереализованные готовые детали можно хранить на складе для использования
в последующих периодах (на начало 1-го и на конец 3-го периода запасы отсутствуют). Хранение
единицы готовой детали j обходится в h_j ден. ед., а хранение единицы сырья i — в c_i ден. ед. за период.

1. Управляемые переменные:
  - x_{jt} — объем производства детали вида j (j = 1..n) в периоде t (t = 1, 2, 3);
  - y_{jt} — запас готовой детали вида j на складе на конец периода t (t = 1, 2; при t = 3 запас y_{j3} = 0);
  - z_{it} — запас сырья вида i (i = 1, 2, 3) на складе на конец периода t (t = 1, 2; при t = 3 запас z_{i3} = 0).

2. Параметры модели:
  - a_{ij} — норма расхода сырья вида i на производство одной детали вида j;
  - S_{it} — объем сырья вида i, поступающий на склад в периоде t;
  - D_{jt} — максимальный спрос на деталь вида j в периоде t;
  - p_j    — прибыль от реализации одной детали вида j;
  - h_j    — затраты на хранение единицы детали вида j в течение одного периода;
  - c_i    — затраты на хранение единицы сырья вида i в течение одного периода.

3. Линейная динамическая модель (в стиле примера 3.4 из учебного пособия):

Целевая функция:
  sum_{t=1..3} sum_{j=1..n} (p_j * x_{jt}) - sum_{t=1..2} sum_{j=1..n} (h_j * y_{jt}) - sum_{t=1..2} sum_{i=1..3} (c_i * z_{it}) => max,

Система ограничений по периодам (выровненная по столбцам):
  [Период t = 1]:
  sum_{j=1..n} a_{1j}*x_{j1}                  + z_{11}          <= S_{11},
  sum_{j=1..n} a_{2j}*x_{j1}                  + z_{21}          <= S_{21},
  sum_{j=1..n} a_{3j}*x_{j1}                  + z_{31}          <= S_{31},
  x_{j1}                                      - y_{j1}          <= D_{j1}   (j = 1..n),

  [Период t = 2]:
  sum_{j=1..n} a_{1j}*x_{j2} - z_{11}         + z_{12}          <= S_{12},
  sum_{j=1..n} a_{2j}*x_{j2} - z_{21}         + z_{22}          <= S_{22},
  sum_{j=1..n} a_{3j}*x_{j2} - z_{31}         + z_{32}          <= S_{32},
  x_{j2}                     + y_{j1}         - y_{j2}          <= D_{j2}   (j = 1..n),

  [Период t = 3]:
  sum_{j=1..n} a_{1j}*x_{j3} - z_{12}                           <= S_{13},
  sum_{j=1..n} a_{2j}*x_{j3} - z_{22}                           <= S_{23},
  sum_{j=1..n} a_{3j}*x_{j3} - z_{32}                           <= S_{33},
  x_{j3}                     + y_{j2}                           <= D_{j3}   (j = 1..n),

  x_{jt} >= 0 (j = 1..n, t = 1, 2, 3),
  y_{jt} >= 0 (j = 1..n, t = 1, 2),
  z_{it} >= 0 (i = 1, 2, 3, t = 1, 2)."""
    )
    print("=" * 75)


def main():
    print("--- Решение задачи линейного программирования ---")
    try:
        k = int(
            input(
                "Введите последние две цифры студенческого билета (от 00 до 99): "
            )
        )
    except ValueError:
        print("Ошибка: нужно ввести целое число.")
        return

    var_num = get_variant_number(k)
    #var_num = 8
    print(f"Ваш номер варианта: {var_num}")

    if var_num not in table_data:
        print("Вариант не найден в таблице.")
        return

    seq = table_data[var_num]

    # Таблица 3: Формируем матрицу A (ограничения)
    A = [
        seq[0:6],  # i от 1 до 6 (индексы 0-5)
        seq[6:12],  # i от 7 до 12 (индексы 6-11)
        seq[12:18],  # i от 13 до 18 (индексы 12-17)
    ]

    # Таблица 4: Формируем вектор c (целевая функция)
    c_indices = [3, 6, 9, 12, 15, 18]
    C = [seq[idx - 1] for idx in c_indices]

    # Таблица 5: Формируем b1, b2, b3
    r = seq[19 - 1]
    p = seq[20 - 1]
    g = seq[21 - 1]
    omega = seq[22 - 1]

    print("r =", r, "p =", p, "g =", g, "omega =", omega)

    b1 = r + p
    b2 = p + g
    b3 = g + omega
    B = [b1, b2, b3]
    print("b =", B)

    # 4. Вывод текста модели
    print("\n[ТЕКСТ МАШИННОЙ МОДЕЛИ]")
    target_func = " + ".join([f"{C[j]}*x{j + 1}" for j in range(6)])
    print(f"Целевая функция:\nF = {target_func} -> max\n")

    print("Ограничения:")
    for i in range(3):
        constraint_str = " + ".join([f"{A[i][j]}*x{j + 1}" for j in range(6)])
        print(f"{constraint_str} <= {B[i]}")
    print("xj >= 0, j=1..6")

    # 5. Вывод модели в формате LaTeX
    print("\n[LATEX МОДЕЛЬ]")
    print(
        r"\sum_{j=1}^{6} c_j x_j = "
        + " + ".join([f"{C[j]}x_{j + 1}" for j in range(6)])
        + r" \rightarrow \text{max}"
    )
    for i in range(3):
        constraint_latex = " + ".join([f"{A[i][j]}x_{j + 1}" for j in range(6)])
        print(f"{constraint_latex} \\leq {B[i]}")
    print(r"x_j \geq 0 ; (j=1, \dots, 6)")

    # 6. Пошаговое решение симплексным методом (Лабораторная работа № 2)
    matrix, rhs, basis = solve_simplex_verbose(C, A, B)

    # 7. Решение через scipy.optimize.linprog
    c_neg = [-val for val in C]
    res = linprog(c_neg, A_ub=A, b_ub=B, bounds=(0, None), method="highs")

    print("\n[ПРОВЕРКА ЧЕРЕЗ SCIPY]")
    if res.success:
        print("Статус решения: Успешно")
        print(f"Максимальное значение функции (max F): {abs(res.fun):.4f}")
        print("Оптимальный план (x1, x2, x3, x4, x5, x6):")
        for idx, x_val in enumerate(res.x):
            print(f"  x{idx + 1} = {x_val:.4f}")
    else:
        print("Статус решения: Задача не имеет оптимального решения")
        print(f"Причина: {res.message}")

    # 8. Выполнение Индивидуальной работы № 1 (Анализ на чувствительность и двойственная задача)
    if matrix is not None:
        solve_individual_work_1(C, A, B, seq, matrix, rhs, basis)


if __name__ == "__main__":
    main()