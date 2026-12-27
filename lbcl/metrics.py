"""Subject-equally-weighted continual metrics; BWT is undefined at stage one."""


def summarize(matrix):
    n = len(matrix)
    if not n or any(len(row) != i + 1 for i, row in enumerate(matrix)):
        raise ValueError('Expected a nonempty triangular seen-subject matrix')
    return dict(stage=n, BCA=sum(matrix[-1]) / n,
                BWT=None if n == 1 else
                sum(matrix[-1][i] - matrix[i][i] for i in range(n - 1)) / (n - 1))
