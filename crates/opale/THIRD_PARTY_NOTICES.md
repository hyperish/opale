# Third-party notices

opale is licensed under the MIT License (`LICENSE`). The scrambled Sobol
sequence that `Sequence::Sobol` samples with is a fork of the `sobol_burley`
crate, ported from Rust to WGSL, and carries material from the works below.
Their notices follow, each with the lines of opale it covers. The kernels are
built into every program that uses opale, so a program that ships in binary
form carries these notices too.

Paths are relative to this folder.

## sobol_burley

Nathan Vegdahl, `sobol_burley` 0.5.0 (<https://github.com/cessen/sobol_burley>,
revision 6902813a11cbd6e02f74df866e2083b1154eba7d), licensed under MIT OR
Apache-2.0, of which opale takes the MIT License. The text below is the
crate's `licenses/MIT.txt`.

- `src/sequence.wgsl` lines 25 to 190:
  the Sobol part of the file, a port of the crate's `sample_4d` for
  dimension set 0 and of the functions it calls (`hash`, `owen_scramble_rev`,
  `sobol_int4_rev` and `u32_to_f32_norm`). Each ported piece names the file
  and lines of the crate it comes from; the lines marked `opale:` are opale's
  changes. The scramble hash in `owen_scramble_rev` is Vegdahl's, from
  "Building a Better LK Hash"
  (<https://psychopath.io/post/2021_01_30_building_a_better_lk_hash>).

```text
Copyright 2021 Nathan Vegdahl

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Joe and Kuo: Sobol direction numbers

- `src/sequence.wgsl` lines 147 to 190:
  the direction vectors in `sobol_rev_pair` and `sobol_rev_3`, the first 16
  of Sobol dimensions 1 to 3 with their bits reversed. The crate's `build.rs`
  makes them from the rows d = 2, 3 and 4 of Joe and Kuo's direction numbers,
  which it ships as `direction_numbers/new-joe-kuo-6.256.txt`
  (<https://web.maths.unsw.edu.au/~fkuo/sobol/>). Dimension 0 is the van der
  Corput sequence, which needs no table.

The crate's `licenses/JOE_KUO.txt`:

```text
The Sobol direction numbers in `direction_numbers/` and some of the code in `build.rs` (demarcated by comments) is from the website
http://web.maths.unsw.edu.au/~fkuo/sobol/

From these papers:
  * S. Joe and F. Y. Kuo, Remark on Algorithm 659: Implementing
    Sobol's quasirandom sequence generator, ACM Trans. Math. Softw. 29,
    49-57 (2003)
  * S. Joe and F. Y. Kuo, Constructing Sobol sequences with better
    two-dimensional projections, SIAM J. Sci. Comput. 30, 2635-2654
    (2008)

Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the
    distribution.

  * Neither the names of the copyright holders nor the names of the
    University of New South Wales and the University of Waikato
    and its contributors may be used to endorse or promote products
    derived from this software without specific prior written
    permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN
IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## hash-prospector: the hash of the seeds

- `src/sequence.wgsl` lines 47 to 58:
  `hash_u32`, the crate's `hash`, which says it is from Christopher Wellons's
  hash-prospector (<https://github.com/skeeto/hash-prospector>). Its shifts
  and multipliers are those of `lowbias32` there; the first XOR is the
  crate's.

hash-prospector is released into the public domain under the Unlicense
(the repository's `UNLICENSE`, checked at revision
ddb158c3ca12e00baf0fb25b719bf29f236a3c1d on 2026-12-02):

```text
This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <http://unlicense.org/>
```

## The method

The crate implements the method of the papers below, which opale cites but
does not take code from.

- Brent Burley, Practical Hash-based Owen Scrambling, Journal of Computer
  Graphics Techniques 9(4), 1-20, 2020
  (<https://jcgt.org/published/0009/04/01/>): the nested uniform scramble by
  hashing the reversed bits, applied to the sample number to shuffle it and
  to each dimension to scramble it, with a seed for every group of four
  dimensions.
- Samuli Laine and Tero Karras, Stratified Sampling for Stochastic
  Transparency, Computer Graphics Forum 30(4), 1197-1204, 2011: scrambling
  every digit at once with one hash, which Vegdahl's hash improves.
