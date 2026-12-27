"""Controles CPU e reprodutíveis para o teste de memória MQAR-8.

Avalia quatro estratégias sem modelo nem treino nos dois conjuntos de teste de
nns_run.data('mqar', 42): 16 e 64 distrações, com os mesmos oito pares chave,
valor, as mesmas quatro consultas e os mesmos alvos. Nenhum modelo é criado e
nenhum tensor é movido para CUDA.
"""
import csv
from pathlib import Path

import numpy as np
import torch

import nns_run

N_KEYS = 16
N_VALS = 16
N_PAIRS = 8
N_QUERIES = 4
Q_TOK = N_KEYS + N_VALS       # 32: marca o início de cada consulta
DIST_BASE = Q_TOK + 1         # 33..36: tokens de distração
DISTRACTORS = (16, 64)
SEED = 42
OUT = Path('results/controle_memoria.csv')


def fmt(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def parse(x, y, distractors):
    """Extrai pares, consultas e alvos, validando o layout da sequência."""
    x = x.numpy()
    y = y.numpy()
    B, L = x.shape
    assert L == 2 * N_PAIRS + distractors + 2 * N_QUERIES, (L, distractors)
    keys, values, queries, targets = [], [], [], []
    for row in range(B):
        k = x[row, :2 * N_PAIRS:2]
        v = x[row, 1:2 * N_PAIRS:2] - N_KEYS
        assert ((0 <= k) & (k < N_KEYS)).all() and ((0 <= v) & (v < N_VALS)).all()
        marks = np.flatnonzero(x[row] == Q_TOK)
        assert len(marks) == N_QUERIES
        assert np.all(np.diff(marks) == 2)
        assert marks[0] == 2 * N_PAIRS + distractors
        dis = x[row, 2 * N_PAIRS:marks[0]]
        assert ((DIST_BASE <= dis) & (dis <= DIST_BASE + 3)).all()
        qk = x[row, marks + 1]
        t = y[row, marks + 1]
        assert ((0 <= qk) & (qk < N_KEYS)).all() and ((0 <= t) & (t < N_VALS)).all()
        assert (y[row, marks] == -100).all()
        assert (y[row, :marks[0]] == -100).all()
        assert all(t[i] == v[np.flatnonzero(k == qk[i])[0]] for i in range(N_QUERIES))
        keys.append(k)
        values.append(v)
        queries.append(qk)
        targets.append(t)
    return dict(chaves=np.stack(keys), valores=np.stack(values),
                consultas=np.stack(queries), alvos=np.stack(targets),
                distrações=distractors, exemplos=B)


def controls(data):
    """Quatro previsões (B, 4) sobre os alvos do conjunto."""
    k, v, q = data['chaves'], data['valores'], data['consultas']
    B = len(q)
    # Aleatório uniforme entre os 16 valores, com semente fixa (azar teórico 6,25%).
    chance = np.random.default_rng(SEED).integers(0, N_VALS, size=q.shape)
    # Valor mais frequente entre os oito pares; empate vence o menor valor.
    moda = np.stack([np.bincount(row, minlength=N_VALS).argmax() for row in v])
    moda = np.repeat(moda[:, None], N_QUERIES, axis=1)
    # Dicionário perfeito: valor associado à chave da consulta.
    dic = np.empty_like(q)
    for i in range(B):
        table = dict(zip(k[i].tolist(), v[i].tolist()))
        assert all(key in table for key in q[i].tolist())
        dic[i] = [table[key] for key in q[i].tolist()]
    # Heurística que ignora a chave consultada e repete o primeiro valor.
    primeiro = np.repeat(v[:, :1], N_QUERIES, axis=1)
    return {'azar': chance, 'valor mais frequente': moda,
            'dicionário perfeito': dic, 'primeiro valor': primeiro}


def main():
    torch.set_num_threads(1)
    vocab, _, tests = nns_run.data('mqar', 42)
    assert vocab == 37 and len(tests) == 2
    sets = {d: parse(*tests[i], d) for i, d in enumerate(DISTRACTORS)}
    base = sets[DISTRACTORS[0]]
    for d in DISTRACTORS[1:]:
        assert sets[d]['exemplos'] == base['exemplos']
        for field in ('chaves', 'valores', 'consultas', 'alvos'):
            np.testing.assert_array_equal(sets[d][field], base[field])

    rows = []
    print('Controles CPU · MQAR-8 · mqar/42 · 1000 exemplos · 4 consultas por exemplo')
    print(f'Azar teórico: {fmt(100 / N_VALS)}%')
    print(f"{'controle':<22}{'distrações':>11}{'acertos':>10}{'total':>9}{'acerto':>10}")
    for d in DISTRACTORS:
        targets = sets[d]['alvos']
        for name, preds in controls(sets[d]).items():
            correct = int((preds == targets).sum())
            total = targets.size
            pct = 100 * correct / total
            rows.append((name, d, correct, total, fmt(pct)))
            print(f'{name:<22}{d:>11}{correct:>10}{total:>9}{fmt(pct) + "%":>10}')

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open('w', encoding='utf-8', newline='') as fp:
        w = csv.writer(fp, delimiter=';')
        w.writerow(['controle', 'distrações', 'acertos', 'total', 'acerto (%)'])
        w.writerows(rows)
    print(f'\nSalvo em {OUT}')


if __name__ == '__main__':
    main()
