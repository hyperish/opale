# Third-party notices

opale is licensed under the MIT License (`LICENSE`). The scrambled Sobol
sequence that `Sequence::Sobol` samples with uses material from the two works
below. Their notices follow, each with the lines of opale it covers. The
kernels are built into every program that uses opale, so a program that ships
in binary form carries these notices too.

Paths are relative to this folder.

## Joe and Kuo: Sobol direction numbers

Covers the direction numbers of Sobol dimensions 1 to 3, which come from the
rows d = 2, 3 and 4 of `new-joe-kuo-6.21201`
(<https://web.maths.unsw.edu.au/~fkuo/sobol/>):

- `src/sequence.wgsl` lines 110 to 150:
  the constants in `sobol_pair` (dimensions 1 and 2, one in each half of a
  word) and `sobol_dimension_3`, made from those rows by Joe and Kuo's
  recurrence.
- `src/sequence.rs` line 36:
  `PARAMETERS`, the values s, a and m of those rows, from which `directions`
  makes the same numbers again to check the shader.
- `src/sequence.rs` lines 150 to 161:
  the ten points the page above prints for `./sobol 10 3 new-joe-kuo-6.21201`,
  used as test data.

Dimension 0 is Joe and Kuo's first dimension, the van der Corput sequence,
which `src/sequence.wgsl` computes with `reverseBits`.

S. Joe and F. Y. Kuo, Remark on Algorithm 659: Implementing Sobol's
quasirandom sequence generator, ACM Trans. Math. Softw. 29, 49-57 (2003).
S. Joe and F. Y. Kuo, Constructing Sobol sequences with better two-dimensional
projections, SIAM J. Sci. Comput. 30, 2635-2654 (2008).

The licence, from <https://web.maths.unsw.edu.au/~fkuo/sobol/licence>
("Licence pertaining to sobol.cc and the accompanying sets of direction
numbers"):

```text
Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the copyright holders nor the names of the
      University of New South Wales and the University of Waikato
      and its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Vegdahl: the scramble hash

Covers the hash of the nested uniform scramble, from Nathan Vegdahl,
"Building a Better LK Hash"
(<https://psychopath.io/post/2021_01_30_building_a_better_lk_hash>), as the
`sobol_burley` crate publishes it in `owen_scramble_rev`
(<https://github.com/cessen/sobol_burley>):

- `src/sequence.wgsl` lines 51 to 59:
  `owen_scramble`, whose lines 53 to 57 are the hash, between the two bit
  reversals.
- `src/sequence.rs` lines 23 to 31:
  the same function on the CPU.

```text
Copyright 2021 Nathan Vegdahl

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## The method

The algorithm is reimplemented from the papers below; no code of theirs is
copied.

- Brent Burley, Practical Hash-based Owen Scrambling, Journal of Computer
  Graphics Techniques 9(4), 1-20, 2020
  (<https://jcgt.org/published/0009/04/01/>): the nested uniform scramble by
  hashing the reversed bits, applied to the sample number to shuffle it and
  to each dimension to scramble it, with a seed for every group of four
  dimensions.
- Samuli Laine and Tero Karras, Stratified Sampling for Stochastic
  Transparency, Computer Graphics Forum 30(4), 1197-1204, 2011: scrambling
  every digit at once with one hash, which Vegdahl's hash improves.
