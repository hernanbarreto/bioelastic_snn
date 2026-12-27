// El lote en CPU: cada grupo de A vidas es un paquete de registros, y los grupos se reparten entre hilos.
#include <atomic>
#include <thread>
#include <vector>
#include "vida.h"

extern "C" {
int lote_ancho() { return A; }
int lote_en_f32() { return sizeof(R) == 4; }
i64 lote_plano(const Conf* c, Plano* q) {
    hacer_plano(*c, *q);
    return (i64)sizeof(Plano);
}
// Dónde está un campo: su comienzo y su largo por vida, el tipo (0 f32, 1 f64, 2 i32, 3 u64, 4 u8, 5 u16) y si va entretejido. Falso si no existe.
int lote_campo(const Plano* q, const char* nombre, i64* en, i64* largo, int* tipo, int* tejido) {
    struct T { static int de(float) { return 0; } static int de(double) { return 1; } static int de(int32_t) { return 2; } static int de(u64) { return 3; }
               static int de(uint8_t) { return 4; } static int de(uint16_t) { return 5; } };
#define X(n, t, l, e) \
    if (!strcmp(nombre, #n)) { *en = q->en[F_##n]; *largo = q->largo[F_##n]; *tipo = T::de(t()); *tejido = e; return 1; }
    CAMPOS(X)
#undef X
    return 0;
}
// `pasos` pasos de todas las vidas de `grupos` grupos. Los bloques van alineados a 64 bytes.
int lote_avanzar(const Plano* q, uint8_t* bloques, i64 grupos, i64 pasos, int hilos) {
    std::atomic<i64> sigue(0);
    auto trabajo = [&] {
        for (i64 g; (g = sigue++) < grupos;) {
            Vida v(*q, bloques + g * q->bytes * A, 0);
            for (i64 i = 0; i < pasos; i++) v.paso();
        }
    };
    std::vector<std::thread> h;
    for (int i = 1; i < hilos; i++) h.emplace_back(trabajo);
    trabajo();
    for (auto& x : h) x.join();
    return 0;
}
}
