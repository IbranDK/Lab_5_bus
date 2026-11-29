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