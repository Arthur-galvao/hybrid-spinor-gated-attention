"""Measure two non-learning policies with the same navigation rules as the networks."""
import csv
from pathlib import Path
import numpy as np
from hybrid_attention_benchmark import generate_maze_dataset, eval_maze_solve_rate


def compare():
    train=generate_maze_dataset(2400,6,14,101)[0].numpy()
    known={x.tobytes() for x in train}
    rows=[]
    for lo,hi,seed in [(6,14,202),(18,34,303)]:
        x,y,s,g,lengths=generate_maze_dataset(1000,lo,hi,seed)
        x,s,g=x.numpy(),s.numpy(),g.numpy()
        assert not any(a.tobytes() in known for a in x)
        assert np.array_equal(y.sum(1).numpy(),lengths+1)
        pos=np.arange(81)[None,:]
        distance=abs(pos//9-g[:,None]//9)+abs(pos%9-g[:,None]%9)
        def solve(p):
            return round(100*eval_maze_solve_rate(p,x,s,g),2)
        random=np.mean([solve(np.random.default_rng(i).random(distance.shape)) for i in range(20)])
        rows.append([f'{lo}–{hi}',round(random,2),solve(1-distance/16),solve(y.numpy())])
    path=Path('results/controle_labirintos.csv')
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        out=csv.writer(fp,delimiter=';')
        out.writerow(['Distância','Aleatório (%)','Seguir a direção do destino (%)','Caminho correto informado (%)'])
        out.writerows(rows)
    print(rows)


if __name__=='__main__':
    compare()
