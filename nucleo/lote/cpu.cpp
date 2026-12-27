// El lote en CPU: cada grupo de A vidas es un paquete de registros, y los grupos se reparten entre hilos.
// Con -DLOTE_HILOS_EN_CPU corre en cambio el camino de la placa, una vida por vez.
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
int lote_campo(const Plano* q, const char* nombre, i64* en, i64* largo, int* tipo, int* tejido) { return buscar_campo(q, nombre, en, largo, tipo, tejido); }
int lote_bajar(const Plano*, uint8_t*, i64) { return 0; }        // en CPU los bloques nunca se fueron
// `pasos` pasos de todas las vidas de `grupos` grupos. Los bloques van alineados a 64 bytes.
int lote_avanzar(const Plano* q, uint8_t* bloques, i64 grupos, i64 pasos, int hilos) {
    std::atomic<i64> sigue(0);
    auto trabajo = [&] {
        for (i64 g; (g = sigue++) < grupos;) {
            for (int c = 0; c < A; c += P) {          // en CPU, A = P: una sola vuelta
                Vida v(*q, bloques + g * q->bytes * A, c);
                for (i64 i = 0; i < pasos; i++) v.paso();
            }
        }
    };
    std::vector<std::thread> h;
    for (int i = 1; i < hilos; i++) h.emplace_back(trabajo);
    trabajo();
    for (auto& x : h) x.join();
    return 0;
}
}
