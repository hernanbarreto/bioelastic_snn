// Las funciones propias del núcleo, sin biblioteca matemática: solo sumas, productos, FMA y bits, así que dan lo mismo en cualquier procesador y en
// la placa. Son las de `Funciones::propias` en nucleo/tasas/src/mate.rs, línea por línea.
#pragma once
#include "base.h"

FN vf exp_(vf x) {
    vf q = (x * vf(1.44269504f) + vf(12582912.0f)) - vf(12582912.0f);
    vf r = fm(q, vf(-6.93145752e-1f), x);
    r = fm(q, vf(-1.42860677e-6f), r);
    vf n = fm(vf(5.082762527590693718096e-04f), r, vf(6.757896990527504603057e-03f));
    n = fm(fm(fm(fm(n, r, vf(5.114512081637298353406e-02f)), r, vf(2.473615434895520810817e-01f)), r, vf(7.257664613233124478488e-01f)), r,
           vf(9.999999999980870924916e-01f));
    vf d = fm(fm(vf(2.159509375685829852307e-02f), r, vf(-2.742335390411667452936e-01f)), r, vf(1.0f));
    vf p = n / d;
    vi k = i_de(q);
    vf y = p * de_bits((k + vi(127)) << 23);
    mf raro = no((k > vi(-126)) & (k < vi(128)));
    if (alguno(raro)) {
        vd z = d_de(p) * de_bits((bits(d_de(k) + vd(6755399441055744.0)) << 52) + bits(vd(1.0)));
        y = si(raro, f_de(z), y);
        y = si(x >= vf(88.72283935546875f), vf(INFINITY), si(x <= vf(-103.97208404541015625f), vf(0.0f), y));
    }
    return y;
}

// x = k ln 2 + r, con |r| <= ln 2 / 2; t trae k en sus bits bajos.
FN vd reduce_ln2(vd x, vd& t) {
    t = fm(x, vd(1.4426950408889634074), vd(6755399441055744.0));
    vd k = t - vd(6755399441055744.0);
    return fm(k, vd(-1.90821492927058770002e-10), fm(k, vd(-6.93147180369123816490e-01), x));
}
// (exp(r) - 1 - r) / r^2
FN vd cola_exp(vd r) {
    vd p = fm(r, vd(1.0 / 6227020800.0), vd(1.0 / 479001600.0));
    p = fm(p, r, vd(1.0 / 39916800.0));
    p = fm(p, r, vd(1.0 / 3628800.0));
    p = fm(p, r, vd(1.0 / 362880.0));
    p = fm(p, r, vd(1.0 / 40320.0));
    p = fm(p, r, vd(1.0 / 5040.0));
    p = fm(p, r, vd(1.0 / 720.0));
    p = fm(p, r, vd(1.0 / 120.0));
    p = fm(p, r, vd(1.0 / 24.0));
    p = fm(p, r, vd(1.0 / 6.0));
    return fm(p, r, vd(0.5));
}
FN vd dos_a_la(vl k) { return de_bits((k + vl((i64)1023)) << 52); }
FN vl entero_de(vd t) { return ((bits(t) << 12) >> 12) - vl((i64)0x8000000000000); }   // k, de los bits de t = k + 1.5 * 2^52

FN vd exp_(vd x) {
    vd t, r = reduce_ln2(acota(x, vd(-1000.0), vd(1000.0)), t);
    vd p = fm(r * r, cola_exp(r), r) + vd(1.0);
    vl k = entero_de(t), h = k >> 1;
    return p * dos_a_la(h) * dos_a_la(k - h);
}
FN vd tanh_(vd x) {
    vd t, r = reduce_ln2(vd(2.0) * menor(valor_abs(x), vd(20.0)), t);
    vd s = dos_a_la(entero_de(t));
    vd e = fm(s, fm(r * r, cola_exp(r), r), s - vd(1.0));
    vd y = e / (e + vd(2.0));
    return si(x < vd(0.0), -y, y);
}
FN vd log_(vd x) {
    vl b = bits(x);
    vl e = (b >> 52) - vl((i64)1023);
    vd m = de_bits((b & vl((i64)0xfffffffffffff)) | bits(vd(1.0)));
    md g = m > vd(1.4142135623730951);
    m = si(g, m * vd(0.5), m);
    vd k = d_de(e) + uno_si(g);
    vd s = (m - vd(1.0)) / (m + vd(1.0)), z = s * s;
    vd p = vd(1.0 / 21.0);
    p = fm(p, z, vd(1.0 / 19.0));
    p = fm(p, z, vd(1.0 / 17.0));
    p = fm(p, z, vd(1.0 / 15.0));
    p = fm(p, z, vd(1.0 / 13.0));
    p = fm(p, z, vd(1.0 / 11.0));
    p = fm(p, z, vd(1.0 / 9.0));
    p = fm(p, z, vd(1.0 / 7.0));
    p = fm(p, z, vd(1.0 / 5.0));
    p = fm(p, z, vd(1.0 / 3.0));
    p = vd(2.0) * fm(s * z, p, s);
    return fm(k, vd(6.93147180369123816490e-01), fm(k, vd(1.90821492927058770002e-10), p));
}
// x^y para x >= 0 e y > 0.
FN vd potencia(vd x, vd y) {
    md m = x > vd(0.0);
    return si(m, exp_(y * log_(si(m, x, vd(1.0)))), vd(0.0));
}
FN void sen_cos(vd x, vd& sen, vd& cose) {
    vd t = fm(x, vd(0.63661977236758134308), vd(6755399441055744.0));
    vd k = t - vd(6755399441055744.0);
    vd r = fm(k, vd(-1.57079632673412561417e+00), x);
    r = fm(k, vd(-6.07710050630396597660e-11), r);
    r = fm(k, vd(-2.02226624879595063154e-21), r);
    vd z = r * r;
    vd s = fm(z, vd(1.0 / 355687428096000.0), vd(-1.0 / 1307674368000.0));
    s = fm(s, z, vd(1.0 / 6227020800.0));
    s = fm(s, z, vd(-1.0 / 39916800.0));
    s = fm(s, z, vd(1.0 / 362880.0));
    s = fm(s, z, vd(-1.0 / 5040.0));
    s = fm(s, z, vd(1.0 / 120.0));
    s = fm(s, z, vd(-1.0 / 6.0));
    s = fm(r * z, s, r);
    vd c = fm(z, vd(1.0 / 20922789888000.0), vd(-1.0 / 87178291200.0));
    c = fm(c, z, vd(1.0 / 479001600.0));
    c = fm(c, z, vd(-1.0 / 3628800.0));
    c = fm(c, z, vd(1.0 / 40320.0));
    c = fm(c, z, vd(-1.0 / 720.0));
    c = fm(c, z, vd(1.0 / 24.0));
    c = fm(c, z, vd(-0.5));
    c = fm(z, c, vd(1.0));
    vl q = bits(t);
    md impar = (q & vl((i64)1)) != vl((i64)0);
    vd a = si(impar, c, s), b = si(impar, s, c);
    sen = si((q & vl((i64)2)) != vl((i64)0), -a, a);
    cose = si(((q + vl((i64)1)) & vl((i64)2)) != vl((i64)0), -b, b);
}
FN vd sen_(vd x) { vd s, c; sen_cos(x, s, c); return s; }
FN vd cos_(vd x) { vd s, c; sen_cos(x, s, c); return c; }
FN vd atan2_(vd y, vd x) {
    vd a = valor_abs(y), b = valor_abs(x);
    vd g = mayor(a, b);
    vd t = si(g > vd(0.0), menor(a, b) / si(g > vd(0.0), g, vd(1.0)), vd(0.0));
    t = t / (vd(1.0) + raiz(vd(1.0) + t * t));                    // dos veces el ángulo mitad
    t = t / (vd(1.0) + raiz(vd(1.0) + t * t));
    vd z = t * t;
    vd p = vd(1.0 / 21.0);
    p = fm(p, z, vd(-1.0 / 19.0));
    p = fm(p, z, vd(1.0 / 17.0));
    p = fm(p, z, vd(-1.0 / 15.0));
    p = fm(p, z, vd(1.0 / 13.0));
    p = fm(p, z, vd(-1.0 / 11.0));
    p = fm(p, z, vd(1.0 / 9.0));
    p = fm(p, z, vd(-1.0 / 7.0));
    p = fm(p, z, vd(1.0 / 5.0));
    p = fm(p, z, vd(-1.0 / 3.0));
    vd r = vd(4.0) * fm(t * z, p, t);
    r = si(a > b, vd(1.57079632679489661923) - r, r);
    r = si(x < vd(0.0), vd(3.14159265358979323846) - r, r);
    return si(y < vd(0.0), -r, r);
}
#ifdef LOTE_F32
// En 32 bits, las mismas cuentas pasan un momento por 64: son pocas por paso.
FN vf tanh_(vf x) { return f_de(tanh_(d_de(x))); }
FN vf potencia(vf x, vf y) { return f_de(potencia(d_de(x), d_de(y))); }
#endif
// Al entero par más cercano, para 0 <= x < 2^51.
FN vd redondea(vd x) { return (x + vd(4503599627370496.0)) - vd(4503599627370496.0); }
