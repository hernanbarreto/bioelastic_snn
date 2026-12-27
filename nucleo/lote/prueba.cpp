// Entradas para los tests: las funciones y los productos del lote contra los del núcleo.
#include "mate.h"
extern "C" void lote_prueba_funcion(int cual, size_t n, const double* x, const double* y, double* r) {
    for (size_t i = 0; i + P <= n; i += P) {
        vd a = carga(x + i), b = carga(y + i), z(0.0);
        switch (cual) {
            case 0: z = d_de(exp_(f_de(a))); break;
            case 1: z = exp_(a); break;
            case 2: z = tanh_(a); break;
            case 3: z = log_(a); break;
            case 4: z = potencia(a, b); break;
            case 5: z = sen_(a); break;
            case 6: z = cos_(a); break;
            case 7: z = atan2_(a, b); break;
            case 8: z = redondea(a); break;
        }
        guarda(r + i, z);
    }
}
extern "C" int lote_ancho() { return P; }
