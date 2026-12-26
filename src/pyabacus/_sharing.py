"""Collectively validate table inputs before entering native MPI windows."""


def shared_inputs(comm, kind, prepare, fingerprint):
    from mpi4py import MPI

    if not isinstance(comm, MPI.Comm):
        raise TypeError("comm must be an mpi4py communicator")
    if not MPI.Is_initialized() or MPI.Is_finalized():
        raise RuntimeError(f"{kind} sharing requires an active MPI runtime")
    if not comm or comm.Is_inter():
        raise ValueError("comm must be a valid MPI intracommunicator")
    if comm.size == 1:
        return prepare()

    try:
        args = prepare()
        signature, error = fingerprint(args), None
    except Exception as exc:
        signature, error = None, str(exc)
    checks = comm.allgather((signature, error))
    for rank, (_, message) in enumerate(checks):
        if message is not None:
            raise ValueError(f"invalid {kind} inputs on rank {rank}: {message}")
    if any(other != signature for other, _ in checks):
        raise ValueError(f"{kind} table inputs must agree across the communicator")
    return args
