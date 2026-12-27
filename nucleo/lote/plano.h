// Dónde está cada cosa. El plano lo calcula C++ a partir de la configuración; el núcleo en Rust pregunta por nombre y no repite la lista.
#pragma once
#include "base.h"

CONSTANTE int CAPAS = 8;         // conexiones, contando la salida
CONSTANTE int LOTE_HEBB = 64;
CONSTANTE int AZARES = 6;        // el actor, los eventos, el mundo, el hipocampo, sus episodios y la vigilancia
enum { AZ_ACTOR, AZ_EVENTO, AZ_MUNDO, AZ_HIP, AZ_EPISODIOS, AZ_VIGILANCIA };
enum { CARRO, MONTANA, ACROBOT, ATRAPAR, PONG };
CONSTANTE int DIARIO = 256;      // renglones del diario por llamada

// Todo en 64 bits para que C, Rust y CUDA vean lo mismo.
struct Conf {
    i64 mundo, capas, tam[CAPAS + 1], n_entrada, n_acc, con_modos, con_sueno, con_profundidad, con_siguiente, reposo, periodo_critico, con_explorar, con_silencio, con_sustento;
    i64 max_asambleas, por_asamblea, n_dg, k_dg, n_sonda, muestras, max_ausentes, n_ausente, max_repasos, bloque, repasos_por_paso, n_min, n_max, giro_comun;
    double eta, amp, k_spk, resolucion, escala, eps_pred, kappa, theta, delta, tau, a_balance, a_error, a_lento, eps_modos, olvido, peso_siguiente, explorar, tau_explorar;
    double theta_on, theta_off, theta_ctx, margen_fiel;
    double E_eq, imp_n, imp_m, g_recompensa, eta_actor, eta_critico, lam, gamma, tau_valencia, tau_activacion, k_temp_valencia, k_temp_activacion,
        k_plast_activacion, temperatura;
    double basal, por_spike, por_sinapsis, e_max, m[24];
};

// nombre, tipo, largo por vida, entretejido (1) o contiguo por vida (0)
// Adelante, lo que el anfitrión mira o toca entre tramos; hasta W, que es el primero de lo demás.
#define CAMPOS(X)                                                                                                                             \
    X(N_DIARIO, int32_t, 1, 1) X(L_DIARIO, double, 5 * DIARIO, 0) X(ENERGIA, double, 1, 1) X(SPK_T, double, 1, 1) X(M_I, int32_t, 12, 1)       \
    X(W, float, nw, 1) X(B, float, nb, 1) X(Y, float, ny, 1) X(ACT, float, na, 1)                                                              \
    X(WA, R, c.n_acc * nf, 1) X(EA, R, c.n_acc * nf, 1) X(WC, R, nf, 1) X(EC, R, nf, 1) X(PHI, R, nf, 1) X(VALOR, R, 1, 1) X(PRED, R, 4, 1)    \
    X(HAY_PREVIO, int32_t, 1, 1) X(HAY_E, int32_t, 1, 1) X(HAY_IMPULSO, int32_t, 1, 1) X(HAY_V, int32_t, 1, 1) X(APRENDIENDO, int32_t, 1, 1)   \
    X(PENDIENTES, int32_t, 1, 1) X(A_PREV, int32_t, 1, 1) X(ACCION, int32_t, 1, 1) X(ALARMA, int32_t, 1, 1) X(REP_ALARMA, int32_t, 1, 1)       \
    X(PASOS, int32_t, 1, 1) X(E_PREVIA, R, 1, 1) X(BALANCE, R, 1, 1) X(ERR, R, 1, 1) X(ERR_LENTO, R, 1, 1) X(EMO_V, R, 1, 1)                   \
    X(EMO_A, R, 1, 1) X(V_PREV, R, 1, 1) X(IMPULSO, R, 1, 1) X(GASTO, double, 1, 1) \
    X(SYN_T, double, 1, 1) X(CUENTA, double, N_CUENTA, 1)                                                                                      \
    /* explorar: el crítico de lo desconocido y sus preferencias, la potencia de los cambios de energía y lo cobrado */                         \
    X(X_U, R, nx_, 1) X(X_E, R, nx_, 1) X(X_V, R, 1, 1) X(X_P, R, 1, 1) X(X_D, R, 1, 1) X(X_HAY, int32_t, 1, 1)                                \
    X(X_W, R, nx_ ? c.n_acc * nf : 0, 1) X(POT_MOV, R, 1, 1) X(COBRADO, R, 1, 1)                                                               \
    X(H, float, nh, 1) X(U, R, nh, 1) X(AT, R, nk2, 1) X(LAM, R, nk, 1) X(POT, R, L1, 1) X(POTENCIA, R, L1, 1) X(CON_POT, int32_t, L1, 1)      \
    X(AL_DIA, int32_t, L1, 1) X(NBUF, int32_t, L1, 1) X(SYN_H, double, L1, 1) X(SPK_L, double, L1, 1) X(SPK_SO, double, L1, 1)                 \
    X(ACOTADOS, int32_t, L1, 1) X(BUF, float, nh ? LOTE_HEBB * nx : 0, 0)                                                                      \
    X(P_ACT, float, c.con_siguiente ? na : 0, 1) X(P_TRAZA, float, c.con_siguiente ? na + L : 0, 1) X(P_VALIA, int32_t, 1, 1)                      \
    X(P_PASO, int32_t, 1, 1) X(S_A, float, ns_a, 1) X(S_P, float, ns_p, 1) X(S_C, float, ns_c, 1) X(S_Q, float, ns_p, 1)                       \
    X(AZAR, u64, 6 * AZARES, 1)                                                                                                                \
    X(N_ASAM, int32_t, 1, 1) X(ACTUAL, int32_t, 4, 1) X(CONTEXTO, int32_t, 1, 1) X(ABIERTOS, int32_t, 1, 1) X(N_VIGILIA, int32_t, 1, 1)        \
    X(CONFIRMADOS, int32_t, 1, 1) X(REFUTADOS, int32_t, 1, 1) X(GUARDADOS, int32_t, 1, 1) X(NOVEDAD, R, 1, 1)                                  \
    X(AS_CLASE, int32_t, ma, 0) X(AS_CONTEXTO, int32_t, ma, 0) X(AS_N, int32_t, ma, 0) X(AS_ULTIMA, int32_t, ma, 0)                            \
    X(AS_OFRECIDOS, int32_t, ma, 0) X(AS_GUARDADOS, int32_t, ma, 0) X(AS_VALIDOS, int32_t, ma, 0) X(AS_HAY, int32_t, ma, 0)                    \
    X(AS_D, R, ma, 0) X(AS_DEBIL, R, ma, 0) X(AS_REF, R, ma, 0) X(AS_SONDA, R, ma, 0) X(AS_REAL, R, ma, 0) X(AS_MU, R, ma * ns, 0)             \
    /* el giro dentado, en bloques de 16 unidades */ X(DG, float, ndg * ns, 0) X(EP_X, uint8_t, me * ns, 0) X(EP_Y, uint8_t, me, 0) X(EP_REF, uint8_t, me, 0)                                   \
    X(EP_CLAVE, uint16_t, me * c.k_dg, 0) X(TABLA, int32_t, tabla, 0)                                                                          \
    X(HAY_BRECHA, int32_t, 1, 1) X(BRECHA, R, 1, 1) X(DESDE, int32_t, 1, 1) X(NECESIDAD, R, 1, 1) X(N_ALARMA, int32_t, 1, 1)                   \
    X(L_ALARMA, int32_t, c.max_ausentes, 0) X(V_SONDAS, int32_t, 1, 1) X(V_MUESTRAS, int32_t, 1, 1) X(V_ALARMAS, int32_t, 1, 1)                \
    X(V_HABITUACIONES, int32_t, 1, 1) X(V_AUSENTES, int32_t, 1, 1)                                                                             \
    X(M_S, double, 12, 1)                                                                \
    X(T_SIN, int32_t, 1, 1) X(ROTA, int32_t, 1, 1)                               \
    /* lugar de trabajo: no pasa nada de un paso a otro */                                                                                     \
    X(T_X, R, c.n_entrada, 1) X(T_E, float, na, 1) X(T_D, float, na, 1) X(T_D2, float, c.con_siguiente ? na : 0, 1) X(T_XA, float, mx, 1)       \
    X(T_XP, float, mx, 1) X(T_X8, R, mx, 1) X(T_Y, R, mx, 1) X(T_Z, R, mx, 1) X(T_FRENO, R, mx, 1) X(T_V, float, mx, 1)                         \
    X(T_DW, float, c.con_profundidad ? mw : 0, 1) X(T_SOLA, float, mx, 1) X(T_ERR, float, mx, 1) X(T_LOGIT, R, 8, 1) X(T_PI, R, 8, 1) X(T_SES, R, 8, 1) X(T_XZ, R, nx_, 1)          \
    X(T_ERRORES, R, c.repasos_por_paso + c.muestras + 1, 1)                                                                                    \
    X(C_X, float, ns, 0) X(C_Q, uint8_t, ns, 0) X(C_ACT, float, ndg, 0) X(C_MAY, float, c.k_dg, 0) X(C_CLAVE, uint16_t, c.k_dg, 0)              \
    X(C_LISTA, int32_t, ma, 0) X(C_AUS, int32_t, c.max_ausentes, 0) X(C_CDF, R, ma, 0) X(C_ELEG, int32_t, me_rep, 0)                           \
    X(C_EPI, int32_t, me_rep, 0) X(C_CLASE, int32_t, me_rep, 0) X(C_H, float, mh, 0) X(C_HT, float, mh, 0)                                     \
    X(C_YB, float, LOTE_HEBB * mk, 0) X(C_YBT, float, LOTE_HEBB * mk, 0) X(C_C, float, mk * mk, 0) X(C_D1, float, mh, 0)                       \
    X(C_D2, float, mh, 0) X(C_U, R, mh, 0) X(C_UT, R, mh, 0) X(C_FILA, R, mk, 0) X(MARGEN, double, 32, 0)

enum Campo {
#define X(n, t, l, e) F_##n,
    CAMPOS(X)
#undef X
        N_CAMPOS
};

// Las cuentas, en el orden de `Cuenta` en nucleo/tasas/src/cerebro.rs (pasos va aparte).
#define CUENTAS(X)                                                                                                                       \
    X(spk_percibir) X(spk_aprender) X(syn_red) X(syn_lectura) X(eventos) X(necesidad) X(compuerta) X(validos) X(modo_aprender)            \
    X(syn_lateral) X(spk_lateral) X(suenos) X(repasos) X(pasos_dormido) X(spk_sueno) X(syn_sueno) X(spk_sonda) X(sondas) X(alarmas)       \
    X(spk_giro) X(syn_guardar) X(syn_vuelta) X(syn_siguiente) X(spk_siguiente) X(eventos_siguiente)             \
    X(necesidad_explorar) X(syn_desconocido) X(delta_u_abs) X(valor_desconocido) X(syn_explorar) X(sesgo_explorar) X(silencio)
enum {
#define X(n) Q_##n,
    CUENTAS(X)
#undef X
        N_CUENTA
};

struct Plano {
    Conf c;
    int L, ns, nf, w0[CAPAS + 2], b0[CAPAS + 2], y0[CAPAS + 2], e0[CAPAS + 2], h0[CAPAS + 2], k0[CAPAS + 2], a0[CAPAS + 2], x0[CAPAS + 2],
        k[CAPAS + 1], sa0[CAPAS + 2], sp0[CAPAS + 2], tabla;
    i64 en[N_CAMPOS], largo[N_CAMPOS], ida_y_vuelta, bytes;       // bytes por vida
};

#ifndef __CUDA_ARCH__
#define FN_HOST static inline
FN_HOST void hacer_plano(const Conf& c, Plano& q) {
    memset(&q, 0, sizeof q);
    q.c = c;
    int L = q.L = (int)c.capas;
    i64 nw = 0, nb = 0, ny = 0, na = c.tam[0], nh = 0, nk = 0, nk2 = 0, nx = 0, ns_a = 0, ns_p = 0, ns_c = 0, mx = c.tam[0] + 1, mw = 0, mh = 0, mk = 0;
    q.e0[0] = 0;
    for (int l = 1; l <= L; l++) {
        i64 n = c.tam[l - 1], m = c.tam[l], k = c.con_modos ? (n + 1 + 3) / 4 : 0;
        q.w0[l] = nw, q.b0[l] = nb, q.y0[l] = ny, q.e0[l] = na, q.h0[l] = nh, q.k0[l] = nk, q.a0[l] = nk2, q.x0[l] = nx, q.sa0[l] = ns_a, q.sp0[l] = ns_p;
        q.k[l] = k;
        nw += m * n, nb += m, na += m, nh += k * (n + 1), nk += k, nk2 += k * k, nx += n + 1;
        if (l < L) ny += m * c.tam[l + 1];
        if (l < L && c.con_siguiente) ns_a += n * n, ns_p += n * m, ns_c += n;
        mx = mx > m + 1 ? mx : m + 1, mw = mw > m * n ? mw : m * n, mh = mh > k * (n + 1) ? mh : k * (n + 1), mk = mk > k ? mk : k;
    }
    q.ns = c.tam[0];
    q.nf = c.n_entrada + (na - c.tam[0] - c.tam[L]);
    i64 ns = q.ns, nf = q.nf, nx_ = c.con_explorar ? ns : 0, L1 = L + 1, ma = c.con_sueno ? c.max_asambleas : 0, me = ma * c.por_asamblea, ndg = c.con_sueno ? c.n_dg : 0;
    i64 me_rep = c.repasos_por_paso + c.muestras + c.max_ausentes + 1;
    i64 tabla = 0;
    if (ma) for (tabla = 1; tabla < 2 * me;) tabla *= 2;
    q.tabla = (int)tabla;
    i64 b = 0;
#define X(n, t, l, e)                    \
    q.en[F_##n] = b;                     \
    q.largo[F_##n] = (l);                \
    b += (q.largo[F_##n] * (i64)sizeof(t) + 7) / 8 * 8;
    CAMPOS(X)
#undef X
    q.ida_y_vuelta = q.en[F_W];
    q.bytes = b;
}
// Dónde está un campo: su comienzo y su largo por vida, el tipo (0 f32, 1 f64, 2 i32, 3 u64, 4 u8, 5 u16) y si va entretejido. Falso si no existe.
struct TipoDe {
    static int de(float) { return 0; }
    static int de(double) { return 1; }
    static int de(int32_t) { return 2; }
    static int de(u64) { return 3; }
    static int de(uint8_t) { return 4; }
    static int de(uint16_t) { return 5; }
};
FN_HOST int buscar_campo(const Plano* q, const char* nombre, i64* en, i64* largo, int* tipo, int* tejido) {
#define X(n, t, l, e)            \
    if (!strcmp(nombre, #n)) {   \
        *en = q->en[F_##n];      \
        *largo = q->largo[F_##n]; \
        *tipo = TipoDe::de(t()); \
        *tejido = e || TODO_TEJIDO; \
        return 1;                \
    }
    CAMPOS(X)
#undef X
    return 0;
}
#endif
