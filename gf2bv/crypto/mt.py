import random

from .. import BitVec
from .._internal import bv_xor_shift_mask


class MersenneTwister:
    def __init__(self, mt, w, n, m, r, a, u, d, s, b, t, c, l):  # noqa: E741
        w1 = (1 << w) - 1
        if len(mt) != n or min(r, u, s, t, l) > w and max(a, b, c, d) > w1:
            raise ValueError("invalid parameters")

        self.mt = list(mt)
        self.w = w
        self.n = n
        self.m = m
        self.r = r
        self.a = a
        self.u = u
        self.d = d
        self.s = s
        self.b = b
        self.t = t
        self.c = c
        self.l = l

        self.w1 = w1
        self.lmsk = w1 & ((1 << r) - 1)
        self.umsk = w1 ^ self.lmsk
        self.mti = 624

    def twist(self):
        for i in range(self.n):
            y = (self.mt[i] & self.umsk) ^ (self.mt[(i + 1) % self.n] & self.lmsk)
            sel = (
                y.broadcast(0, 32) & self.a
                if isinstance(y, BitVec)
                else (y & 1) * self.a
            )
            self.mt[i] = self.mt[(i + self.m) % self.n] ^ (y >> 1) ^ sel

    def temper(self, y):
        if isinstance(y, BitVec) and len(y._bits) == self.w:
            # Fused path: each `y ^= (y shift) & mask` becomes one C call,
            # avoiding two intermediate tuple allocations per stage. This is
            # the hot path for symbolic MT state recovery.
            bits = y._bits
            bits = bv_xor_shift_mask(bits, self.u, True, self.d)
            bits = bv_xor_shift_mask(bits, self.s, False, self.w1 & self.b)
            bits = bv_xor_shift_mask(bits, self.t, False, self.w1 & self.c)
            bits = bv_xor_shift_mask(bits, self.l, True, self.w1)
            return BitVec(bits)
        y ^= (y >> self.u) & self.d
        y ^= (y << self.s) & self.w1 & self.b
        y ^= (y << self.t) & self.w1 & self.c
        y ^= y >> self.l
        return y

    def __call__(self):
        if self.mti >= self.n:
            self.twist()
            self.mti = 0
        y = self.mt[self.mti]
        self.mti += 1
        return self.temper(y)

    @property
    def _temper_output_map(self):
        # Lazy, per-instance cache. For each output bit index p, list the input
        # bit indices whose XOR produces temper(y) bit p. Computed by running
        # the integer temper on each basis vector 1<<i.
        cache = self.__dict__.get("_temper_output_map_cache")
        if cache is not None:
            return cache
        maps: list[list[int]] = [[] for _ in range(self.w)]
        for i in range(self.w):
            y = 1 << i
            y ^= (y >> self.u) & self.d
            y ^= (y << self.s) & self.w1 & self.b
            y ^= (y << self.t) & self.w1 & self.c
            y ^= y >> self.l
            for p in range(self.w):
                if (y >> p) & 1:
                    maps[p].append(i)
        self.__dict__["_temper_output_map_cache"] = maps
        return maps

    def _getrandbits_word(self, k):
        # Fast path for symbolic BitVec when few output bits are requested:
        # compute only those bits via the precomputed temper linear map. For
        # MT19937 the average hamming weight per output bit is ~5, so for
        # small k this beats the full-temper path which always does ~59
        # PyLong XORs regardless of k. The threshold of half the word
        # width keeps the break-even on the cautious side — beyond that the
        # full temper reuses intermediate results and wins.
        if self.mti >= self.n:
            self.twist()
            self.mti = 0
        y = self.mt[self.mti]
        self.mti += 1
        if (
            isinstance(y, BitVec)
            and len(y._bits) == self.w
            and k <= self.w // 2
        ):
            maps = self._temper_output_map
            bits = y._bits
            out: list[int] = []
            for p in range(self.w - k, self.w):
                indices = maps[p]
                if not indices:
                    out.append(0)
                    continue
                r = bits[indices[0]]
                for idx in indices[1:]:
                    r = r ^ bits[idx]
                out.append(r)
            return BitVec(tuple(out))
        r = self.temper(y)
        if isinstance(r, BitVec):
            return r[self.w - k :]
        return r >> (self.w - k)

    def getrandbits(self, k=None):
        """Uses the CPython's implementation of random.getrandbits()"""
        if k is None:
            k = self.w
        if k < 0:
            raise ValueError("number of bits cannot be negative")
        if k == 0:
            return 0
        if k <= self.w:
            return self._getrandbits_word(k)
        words = (k - 1) // self.w + 1
        x = 0
        for i in range(words):
            r = self._getrandbits_word(min(k, self.w))
            if isinstance(r, BitVec):
                x |= r.lshift_ext(self.w * i)
            else:
                x |= r << (self.w * i)
            k -= self.w
        return x


class MT19937(MersenneTwister):
    """32-bit Mersenne Twister by Matsumoto and Nishimura, 1998"""

    def __init__(self, mt):
        super().__init__(
            mt,
            32,
            624,
            397,
            31,
            0x9908B0DF,
            11,
            0xFFFFFFFF,
            7,
            0x9D2C5680,
            15,
            0xEFC60000,
            18,
        )

    def to_python_random(self):
        r = random.Random(0)
        r.setstate((3, (*self.mt, self.mti), None))
        return r
