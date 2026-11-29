"""
Запуск: python src/main.py -i data/variant.csv [--png docs/wait_vs_lambda.png]
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


# =========================
# Модель
# =========================
@dataclass(frozen=True)
class QueueParams:
    lam: float  # интенсивность потока заявок λ, 1/с
    mu: float   # интенсивность обслуживания μ, 1/с
    n: int = 1  # число каналов


@dataclass(frozen=True)
class ReliabilityParams:
    mtbf: float  # среднее время безотказной работы, ч
    mttr: float  # среднее время восстановления, ч


@dataclass(frozen=True)
class Scenario:
    name: str
    queue: QueueParams
    reliability: ReliabilityParams
    deadline_ms: float  # допустимое время ожидания, мс


@dataclass(frozen=True)
class QueueMetrics:
    rho: float     # коэффициент загрузки
    p_idle: float  # вероятность простоя (в системе нет заявок)
    p_wait: float  # вероятность ожидания (заявка попадает в очередь)
    L: float       # среднее число заявок в системе
    Lq: float      # среднее число заявок в очереди
    W: float       # среднее время пребывания, с
    Wq: float      # среднее время ожидания, с


# =========================
# Расчётные функции
# =========================
def rho(lam: float, mu: float, n: int) -> float:
    """Коэффициент загрузки ρ = λ / (n·μ)."""
    return lam / (n * mu)


def mm1_metrics(lam: float, mu: float) -> QueueMetrics:
    """Характеристики M/M/1 (требуется ρ < 1)."""
    r = rho(lam, mu, 1)
    if r >= 1:
        raise ValueError(f"M/M/1 неустойчива: ρ = {r:.4f} >= 1")
    return QueueMetrics(
        rho=r,
        p_idle=1 - r,
        p_wait=r,
        L=r / (1 - r),
        Lq=r * r / (1 - r),
        W=1 / (mu - lam),
        Wq=r / (mu - lam),
    )


def _erlang_terms(a: float, n: int) -> tuple[float, float]:
    """Возвращает (Σ_{k=0}^{n-1} a^k/k!, a^n/n!) без вычисления факториалов."""
    term, total = 1.0, 0.0
    for k in range(n):
        total += term
        term *= a / (k + 1)
    return total, term


def erlang_c(lam: float, mu: float, n: int) -> float:
    """Формула Эрланга C: вероятность того, что заявка попадёт в очередь."""
    a = lam / mu
    r = a / n
    if r >= 1:
        raise ValueError(f"M/M/{n} неустойчива: ρ = {r:.4f} >= 1")
    head, last = _erlang_terms(a, n)
    tail = last / (1 - r)
    return tail / (head + tail)


def mmn_metrics(lam: float, mu: float, n: int) -> QueueMetrics:
    """Характеристики M/M/n по формулам Эрланга (требуется ρ < 1)."""
    r = rho(lam, mu, n)
    if r >= 1:
        raise ValueError(f"M/M/{n} неустойчива: ρ = {r:.4f} >= 1")
    a = lam / mu
    c = erlang_c(lam, mu, n)
    head, last = _erlang_terms(a, n)
    p0 = 1 / (head + last / (1 - r))
    lq = c * r / (1 - r)
    wq = c / (n * mu - lam)
    return QueueMetrics(rho=r, p_idle=p0, p_wait=c, L=lq + a, Lq=lq,
                        W=wq + 1 / mu, Wq=wq)

def availability(mtbf: float, mttr: float) -> float:
    """Коэффициент готовности A = MTBF / (MTBF + MTTR)."""
    return mtbf / (mtbf + mttr)


def wait_exceeds(lam: float, mu: float, n: int, t: float) -> float:
    """P(Wq > t) = C(n, a) · exp(-(nμ - λ)·t); для n = 1 это ρ·exp(-(μ - λ)·t)."""
    return erlang_c(lam, mu, n) * math.exp(-(n * mu - lam) * t)


# =========================
# Ввод данных
# =========================
def _make_scenario(row: dict, idx: int) -> Scenario:
    try:
        sc = Scenario(
            name=str(row["scenario"]).strip(),
            queue=QueueParams(float(row["lam"]), float(row["mu"]), int(row["n"])),
            reliability=ReliabilityParams(float(row["mtbf"]), float(row["mttr"])),
            deadline_ms=float(row["deadline_ms"]),
        )
    except KeyError as e:
        raise ValueError(f"В строке #{idx} нет обязательного столбца: {e}") from e
    except (TypeError, ValueError) as e:
        raise ValueError(f"В строке #{idx} некорректное число: {e}") from e
    values = (sc.queue.lam, sc.queue.mu, sc.queue.n, sc.reliability.mtbf,
              sc.reliability.mttr, sc.deadline_ms)
    if any(not math.isfinite(float(v)) for v in values):
        raise ValueError(f"В строке #{idx} ('{sc.name}') параметры должны быть конечными числами")
    if any(v <= 0 for v in values):
        raise ValueError(f"В строке #{idx} ('{sc.name}') все параметры должны быть > 0")
    if sc.queue.n < 1:
        raise ValueError(f"В строке #{idx} ('{sc.name}') число каналов n должно быть целым >= 1")
    return sc
def load_scenarios(path: Path) -> list[Scenario]:
    """Читает сценарии из CSV (заголовок: scenario,lam,mu,n,mtbf,mttr,deadline_ms)."""
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Поддерживаются только файлы .csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Файл не содержит данных.")
    return [_make_scenario(r, i) for i, r in enumerate(rows, start=1)]

# =========================
# Вывод
# =========================
def print_metrics(title: str, m: QueueMetrics) -> None:
    print(title)
    print(f"  ρ (загрузка)                    = {m.rho:.4f}")
    print(f"  P0 (вероятность простоя)        = {m.p_idle:.4f}")
    print(f"  P(ожидания)                     = {m.p_wait:.4f}")
    print(f"  L  (заявок в системе)           = {m.L:.4f}")
    print(f"  Lq (заявок в очереди)           = {m.Lq:.4f}")
    print(f"  W  (время пребывания)           = {m.W * 1000:.4f} мс")
    print(f"  Wq (время ожидания)             = {m.Wq * 1000:.4f} мс")


def fmt_prob(p: float) -> str:
    """Вероятность: обычная запись, а для очень малых значений — экспоненциальная."""
    return f"{p:.6f}" if p >= 1e-4 else f"{p:.2e}"


def print_table(rows: list[list[str]], headers: list[str]) -> None:
    widths = [max(len(x) for x in col) for col in zip(headers, *rows)]

    def fmt(values: list[str]) -> str:
        return " | ".join(v.ljust(w) for v, w in zip(values, widths))

    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt(r))


def analyse(sc: Scenario, max_miss: float, min_avail: float) -> list[str]:
    """Печатает отчёт по сценарию, возвращает строку итоговой таблицы."""
    q, rel = sc.queue, sc.reliability
    t = sc.deadline_ms / 1000
    print("=" * 68)
    print(f"Сценарий: {sc.name}")
    print(f"λ = {q.lam:g} 1/с, μ = {q.mu:g} 1/с, n = {q.n}, "
          f"дедлайн ожидания = {sc.deadline_ms:g} мс")
    print("=" * 68)

    summary = [sc.name]
    blocks = [("Шина M/M/1 (один канал)", 1)]
    if q.n > 1:
        blocks.append((f"Шина M/M/{q.n} (каналов: {q.n})", q.n))
    for title, n in blocks:
        r = rho(q.lam, q.mu, n)
        print(f"\n{title}")
        if r >= 1:
            print(f"  ρ = {r:.4f} >= 1 -> система НЕУСТОЙЧИВА, очередь растёт "
                  f"неограниченно, характеристики не определены")
            summary += [f"{r:.3f}", "—", "—"]
            continue
        m = mm1_metrics(q.lam, q.mu) if n == 1 else mmn_metrics(q.lam, q.mu, n)
        print_metrics("  Характеристики:", m)
        miss = wait_exceeds(q.lam, q.mu, n, t)
        verdict = "допустима" if miss <= max_miss else "ПРЕВЫШАЕТ допустимую"
        label = f"P(Wq > {sc.deadline_ms:g} мс)"
        print(f"  {label.ljust(32)}= {fmt_prob(miss)} -> {verdict}"
              f" (порог {max_miss:g})")
        summary += [f"{r:.3f}", f"{m.Wq * 1000:.3f}", fmt_prob(miss)]

    a = availability(rel.mtbf, rel.mttr)
    downtime = (1 - a) * 8760
    print("\nНадёжность шины")
    print(f"  MTBF = {rel.mtbf:g} ч, MTTR = {rel.mttr:g} ч")
    print(f"  A = MTBF / (MTBF + MTTR)        = {a:.6f}")
    print(f"  Простой за год                  = {downtime:.2f} ч")
    print("  Заключение: " + ("готовность достаточна" if a >= min_avail
                              else "готовность НЕДОСТАТОЧНА") +
          f" (требуется A >= {min_avail:g})")
    summary.append(f"{a:.5f}")
    print()
    return summary


def plot_png(sc: Scenario, path: Path) -> None:
    """Сохраняет график Wq(λ) для M/M/1 и M/M/n (требуется matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = sc.queue
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for n, color in ((1, "#C00000"), (q.n, "#4472C4")):
        if n == 1 and q.n == 1:
            color = "#4472C4"
        top = 0.98 * n * q.mu
        lams = [top * i / 400 for i in range(1, 401)]
        wq = [erlang_c(x, q.mu, n) / (n * q.mu - x) * 1000 for x in lams]
        ax.plot(lams, wq, color=color, label=f"M/M/{n}")
        if n == 1 and q.n > 1:
            ax.axvline(q.mu, color=color, ls=":", lw=1)
    ax.axvline(q.lam, color="gray", ls="--", lw=1, label=f"λ = {q.lam:g} 1/с")
    ax.axhline(sc.deadline_ms, color="green", ls="--", lw=1,
               label=f"дедлайн {sc.deadline_ms:g} мс")
    ax.set_ylim(0, 4 * sc.deadline_ms)
    ax.set_xlabel("Интенсивность потока λ, 1/с")
    ax.set_ylabel("Среднее время ожидания Wq, мс")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Практическая №5: СМО (M/M/1, M/M/n) и надёжность. Вариант: шина")
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="CSV-файл с параметрами сценариев")
    parser.add_argument("--max-miss", type=float, default=0.01,
                        help="допустимая вероятность P(Wq > дедлайна), по умолчанию 0.01")
    parser.add_argument("--min-avail", type=float, default=0.999,
                        help="требуемый коэффициент готовности, по умолчанию 0.999")
    parser.add_argument("--png", type=Path,
                        help="сохранить график Wq(λ) для первого сценария в PNG")
    args = parser.parse_args()

    if not (0 <= args.max_miss <= 1):
        parser.error("--max-miss должен быть в диапазоне [0, 1]")
    if not (0 < args.min_avail <= 1):
        parser.error("--min-avail должен быть в диапазоне (0, 1]")
    scenarios = load_scenarios(args.input)
    rows = [analyse(sc, args.max_miss, args.min_avail) for sc in scenarios]

    n = max(sc.queue.n for sc in scenarios)
    headers = ["Сценарий", "ρ(1)", "Wq(1)", "P(1)"]
    if n > 1:
        headers += [f"ρ({n})", f"Wq({n})", f"P({n})"]
    print("Сводная таблица (Wq — среднее время ожидания, мс; "
          "P — вероятность превысить дедлайн)")
    print_table(rows, headers + ["A"])
    if args.png:
        plot_png(scenarios[0], args.png)
        print(f"\nPNG сохранён: {args.png}")


if __name__ == "__main__":
    main()
