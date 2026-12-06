"""Host arithmetic fixture for the packed stack's spectral W batching."""

from random import Random
import json


def fixture(n, aux, occupied, tile):
    rng = Random(7331)
    c = [[rng.randrange(-3, 4) for _ in range(occupied)] for _ in range(n)]
    p = [[[rng.randrange(-3, 4) for _ in range(occupied)]
          for _ in range(occupied)] for _ in range(aux)]
    expected = [
        [[sum(c[u][i] * p[q][i][j] * c[v][j]
              for i in range(occupied) for j in range(occupied)) for v in range(n)]
         for u in range(n)]
        for q in range(aux)
    ]
    a2 = 4 * aux * aux
    batch_capacity = a2 // (n * occupied)
    batches, outputs = [], []
    for begin in range(0, aux, tile):
        panel = min(tile, aux - begin)
        q = 0
        while q < panel:
            count = max(1, min(batch_capacity, panel - q))
            assert count == 1 or count * n * occupied <= a2
            # Interpret each C @ bar_P result as an n-by-occupied column-major
            # slab with stride n*occupied. A column of the shared GEMM is one
            # occupied index from one auxiliary, in that order.
            shared = [
                sum(c[u][i] * p[begin + q + slot][i][j] for i in range(occupied))
                for slot in range(count) for j in range(occupied) for u in range(n)
            ]
            for slot in range(count):
                stride = slot * n * occupied
                outputs.append([
                    [sum(shared[stride + j * n + u] * c[v][j]
                         for j in range(occupied)) for v in range(n)]
                    for u in range(n)
                ])
            q += count
            batches.append(count)
    assert outputs == expected
    return dict(n=n, auxiliaries=aux, occupied_rank=occupied, tile=tile,
                scratch_batch_capacity=batch_capacity, batches=batches, max_abs_delta=0)


if __name__ == "__main__":
    print(json.dumps(dict(status="PASS", cases=[fixture(9, 17, 1, 8), fixture(13, 5, 3, 5)]),
                     indent=2))
