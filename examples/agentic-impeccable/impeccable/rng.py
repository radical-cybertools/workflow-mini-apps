"""SplitMix64 and the draws built on it: integer arithmetic only, so every machine agrees bit
for bit."""

M = (1 << 64) - 1


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return z ^ (z >> 31)


def mix(*vals: int) -> int:
    """Fold integers into one 64-bit hash, order-sensitive."""
    h = 0
    for v in vals:
        h = splitmix64(h ^ (v & M))
    return h


def uniform(h: int) -> float:
    """A float in [0, 1) from the top 53 bits of ``h``."""
    return (h >> 11) * 2.0**-53


def normal12(key: int) -> float:
    """An approximately standard normal draw: twelve uniforms, summed, minus six."""
    s, h = 0.0, key
    for _ in range(12):
        h = splitmix64(h)
        s += uniform(h)
    return s - 6.0
