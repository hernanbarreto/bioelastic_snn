# Código de terceros

El núcleo reproduce algoritmos de NumPy y de OpenBLAS, los dos con licencia BSD de 3 cláusulas, y las reglas de un juego de MinAtar, que es GPL.
No incluye sus binarios.

- **NumPy** (Copyright (c) 2005-2025, NumPy Developers): `src/zigurat.rs` (las tablas de la normal), `src/azar.rs` (SeedSequence, PCG64,
  Mersenne Twister y las distribuciones), `src/suma.rs` (la suma por pares) y `exp32` en `src/mate.rs`. PCG64: Copyright 2014 Melissa O'Neill, licencia MIT.
- **OpenBLAS** (Copyright (c) 2011-2014, The OpenBLAS Project): `src/blas.rs` sigue el orden de operaciones de los núcleos de Haswell.

- **MinAtar** (Kenny Young y Tian Tian, licencia GPL): `src/mundos/breakout.rs` sigue las reglas de `minatar/environments/breakout.py`. Si el
  núcleo se distribuye, ese archivo puede arrastrar la GPL. Se puede sacar sin tocar nada más que `mundos/mod.rs`, `vida.rs` y `nucleo.py`; Breakout
  sigue corriendo en Python.

Las funciones exp, tanh y arcotangente de NumPy para AVX-512 vienen de la biblioteca SVML de Intel. No se copiaron: el núcleo las llama
por puntero dentro de la instalación de NumPy.

## Licencia BSD de 3 cláusulas

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holders nor the names of any contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
