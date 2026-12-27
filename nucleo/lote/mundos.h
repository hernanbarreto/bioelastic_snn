    // Va adentro de Vida (vida.h). Los mundos: nucleo/tasas/src/mundos, con la dinámica siempre en 64 bits. Lo que se sortea, carril por carril.
    //   M_S  el estado; M_I  0: paso del mundo, 1: paso del episodio, 2: empezó uno nuevo, 3: cuándo empezó, y lo de cada mundo
    // Una línea del diario: tipo y cuatro números. 0, un episodio (inicio, fin, retorno, largo, con fin); en Pong, 1 saque (cuándo), 2 llegada
    // (cuándo, golpe, nivel), 3 cambio de nivel (cuándo, nivel, golpes del bloque).
#define MS(i) D(M_S, i)
#define MI(i) I(M_I, i)
    DENTRO_ void anotar(int v, double tipo, double a, double b_, double c_, double d) const {
        int32_t* n = I(N_DIARIO, 0) + v;
        if (*n >= DIARIO) {
            I(ROTA, 0)[v] = 2;
            return;
        }
        double* l = s<double>(F_L_DIARIO, v) + 5 * (size_t)(*n)++;
        l[0] = tipo, l[1] = a, l[2] = b_, l[3] = c_, l[4] = d;
    }
    DENTRO_ static double entre(u64* r, double a, double b_) { return a + (b_ - a) * uniforme(r); }
    DENTRO_ static vd en_f32(vd x) { return d_de(f_de(x)); }

    DENTRO_ vi simbolo(mf& hay) const {
        hay = carga(MI(2)) == vi(0);
        const vd cero(0.0);
        auto dos = [=] FN_LAMBDA(md a, md b_) { return si(a32(a), 2, 0) + si(a32(b_), 1, 0); };
        switch (c.mundo) {
            case CARRO: return dos(en_f32(carga(MS(3))) >= cero, en_f32(carga(MS(2))) >= cero);
            case MONTANA: return dos(en_f32(carga(MS(1))) >= cero, en_f32(carga(MS(0))) >= vd(-3.14159265358979323846 / 6.0));
            case ACROBOT: return dos(carga(MS(2)) >= cero, carga(MS(0)) >= cero);
            case ATRAPAR: {
                vi col = carga(MI(5)), pal = carga(MI(6));
                return si(col < pal, 0, si(col == pal, 1, 2));
            }
            default: {
                // Pong: el sitio de la pelota relativo a la paleta, si se vio antes y ahora
                vi antes = carga(MI(5)), ahora = sitio();
                guarda(MI(5), ahora);
                hay = (antes >= vi(0)) & (ahora >= vi(0));
                vi r(0);
                CARRILES(v, hay) pon(r, v, en(ahora, v) * 4 / (int)c.m[13]);
                return r;
            }
        }
    }
    DENTRO_ static vd piso(vd x) {      // floor, para |x| < 2^31
        vd t_ = d_de(i_de(x));
        return si(t_ > x, t_ - vd(1.0), t_);
    }
    // Pong: M_S 0 py, 1 bx, 2 by, 3 vx, 4 vy, 5 velocidad, 6 paleta; M_I 4 hay pelota, 5 sitio previo, 6 espera, 7 nivel, 8 llegadas, 9 golpes
    DENTRO_ vi sitio() const {
        vd n(c.m[13]);
        vd rel = (carga(MS(2)) - carga(MS(0))) / vd(c.m[1]) + vd(0.5);
        return si(carga(MI(4)) != vi(0), i_de(acota(piso(rel * n), vd(0.0), n - vd(1.0))), vi(-1));
    }

    DENTRO_ void gauss(int de, int n, vd u, double sig2) const {
        for (int i = 0; i < n; i++) {
            vd d = u - vd(i == n - 1 ? 1.0 : (double)i * (1.0 / (double)(n - 1)));
            guarda(Z(T_X, de + i), exp_(r_de(-(d * d) / vd(sig2))));
        }
    }
    DENTRO_ void codificar(vi previa) const {
        int lineas = 0;
        const mf todas = previa == previa;
        switch (c.mundo) {
            case CARRO: {
                const double lo[4] = {-2.4, -3.0, -0.2095, -3.5}, hi[4] = {2.4, 3.0, 0.2095, 3.5};
                for (int j = 0; j < 4; j++) gauss(11 * j, 11, acota((en_f32(carga(MS(j))) - vd(lo[j])) / vd(hi[j] - lo[j]), vd(0.0), vd(1.0)), c.m[23]);
                lineas = 44;
                break;
            }
            case MONTANA: {
                vd u = (en_f32(carga(MS(0))) - vd(-1.2)) / vd(0.6 - -1.2), w = (en_f32(carga(MS(1))) + vd(0.07)) / vd(2.0 * 0.07);
                gauss(0, 9, u, c.m[23]);
                vr g[9];
                for (int i = 0; i < 9; i++) g[i] = carga(Z(T_X, i));
                gauss(9, 9, w, c.m[23]);
                vr h[9];
                for (int i = 0; i < 9; i++) h[i] = carga(Z(T_X, 9 + i));
                for (int i = 0; i < 9; i++)
                    for (int j = 0; j < 9; j++) guarda(Z(T_X, 9 * i + j), g[i] * h[j]);
                lineas = 81;
                break;
            }
            case ACROBOT: {
                const double pi = 3.14159265358979323846, vel[2] = {4.0 * pi, 9.0 * pi};
                for (int j = 0; j < 2; j++) {
                    vd u = carga(MS(j)) / vd(2.0 * pi);
                    u = si(u < vd(0.0), u + vd(1.0), u + vd(0.0));
                    vd w = acota((carga(MS(2 + j)) + vd(vel[j])) / vd(2.0 * vel[j]), vd(0.0), vd(1.0));
                    for (int i = 0; i < 11; i++) {
                        vd d = valor_abs(u - vd((double)i / 11.0));
                        d = menor(d, vd(1.0) - d) * vd(11.0);
                        guarda(Z(T_X, 11 * j + i), exp_(r_de(-(d * d) / vd(2.0))));
                        vd f = (w - vd(i == 10 ? 1.0 : (double)i * 0.1)) * vd(10.0);
                        guarda(Z(T_X, 11 * (2 + j) + i), exp_(r_de(-(f * f) / vd(2.0))));
                    }
                }
                lineas = 44;
                break;
            }
            case ATRAPAR:
                CARRILES(v, todas) {
                    int fila = MI(4)[v], col = MI(5)[v], pal = MI(6)[v];
                    Z(T_X, col + 4 - pal)[v] = (R)((double)(1 + fila) / 10.0);
                    Z(T_X, 9 + pal)[v] = 1;
                }
                lineas = 14;
                break;
            default: {
                int n = (int)c.m[13], sp = (int)c.m[14];
                vi s_ = sitio();
                vd fuerza = vd(0.1) + vd(0.9) * acota(carga(MS(1)) / vd(c.m[0]), vd(0.0), vd(1.0));
                vd lugar_ = acota(piso(carga(MS(0)) / vd(c.m[1]) * vd((double)sp)), vd(0.0), vd((double)sp - 1.0));
                CARRILES(v, todas) {
                    // la entrada del paso anterior: un solo sitio con su intensidad
                    int antes = MI(10)[v], ahora = en(s_, v);
                    if (antes >= 0) Z(T_X, n + antes)[v] = (R)MS(7)[v];
                    MI(10)[v] = ahora;
                    if (ahora >= 0) {
                        Z(T_X, ahora)[v] = (R)en(fuerza, v);
                        MS(7)[v] = en(fuerza, v);
                    }
                    if (sp > 0) Z(T_X, 2 * n + 3 + (int)en(lugar_, v))[v] = 1;
                }
                lineas = 2 * n;
            }
        }
        CARRILES(v, todas) {
            int a = en(previa, v);
            if (a >= 0) Z(T_X, lineas + a)[v] = 1;
        }
    }

    DENTRO_ static void derivada(const vd* y, vd a, vd* d) {
        const double pi = 3.14159265358979323846, g = 9.8;
        vd s2, c2, d1t = y[2], d2t = y[3];
        sen_cos(y[1], s2, c2);
        vd d1 = vd(0.25) + (vd(1.25) + vd(1.0) * c2) + vd(1.0) + vd(1.0);
        vd d2 = (vd(0.25) + vd(0.5) * c2) + vd(1.0);
        vd phi2 = vd(0.5 * g) * cos_(y[0] + y[1] - vd(pi / 2.0));
        vd phi1 = vd(-0.5) * (d2t * d2t) * s2 - vd(1.0) * d2t * d1t * s2 + vd(1.5 * g) * cos_(y[0] - vd(pi / 2.0)) + phi2;
        vd dd2 = (a + d2 / d1 * phi1 - vd(0.5) * (d1t * d1t) * s2 - phi2) / (vd(0.25 + 1.0) - (d2 * d2) / d1);
        d[0] = d1t, d[1] = d2t, d[2] = -(d2 * dd2 + phi1) / d1, d[3] = dd2;
    }
    DENTRO_ static vd envolver(vd x) {
        const double pi = 3.14159265358979323846;
        for (md m = x > vd(pi); alguno(m); m = x > vd(pi)) x = si(m, x - vd(pi - -pi), x);
        for (md m = x < vd(-pi); alguno(m); m = x < vd(-pi)) x = si(m, x + vd(pi - -pi), x);
        return x;
    }
    // El mundo cobra lo que gastó pensar y el juego paga o cobra.
    DENTRO_ void vivir_un_paso(vi a, vd spk, vd syn) const {
        const vd cero(0.0), uno(1.0);
        vd gasto = vd(c.basal) + vd(c.por_spike) * spk + vd(c.por_sinapsis) * syn, e = carga(D(ENERGIA, 0)), acto = d_de(a);
        guarda(D(GASTO, 0), carga(D(GASTO, 0)) + gasto);
        vi t_ = carga(MI(0)) + vi(1), ep = carga(MI(1)) + vi(1);
        guarda(MI(0), t_);
        const vd tope(c.e_max);
        mf fin, nuevo;
        vd retorno(cero);
        switch (c.mundo) {
            case CARRO: {
                vd x = carga(MS(0)), xp = carga(MS(1)), th = carga(MS(2)), thp = carga(MS(3)), sen, cose;
                double total = 0.1 + 1.0, ml = 0.1 * 0.5;
                vd f = si(a64(a == vi(1)), vd(10.0), vd(-10.0));
                sen_cos(th, sen, cose);
                vd temp = (f + vd(ml) * (thp * thp) * sen) / vd(total);
                vd thpp = (vd(9.8) * sen - cose * temp) / (vd(0.5) * (vd(4.0 / 3.0) - vd(0.1) * (cose * cose) / vd(total)));
                vd xpp = temp - vd(ml) * thpp * cose / vd(total);
                x = x + vd(0.02) * xp, th = th + vd(0.02) * thp;
                guarda(MS(1), xp + vd(0.02) * xpp);
                guarda(MS(3), thp + vd(0.02) * thpp);
                guarda(MS(0), x);
                guarda(MS(2), th);
                vd lim(12.0 * 2.0 * 3.14159265358979323846 / 360.0);
                fin = a32((x < vd(-2.4)) | (x > vd(2.4)) | (th < -lim) | (th > lim));
                nuevo = fin | (ep >= vi((int32_t)c.m[0]));
                e = menor(e - gasto + si(a64(fin), vd(-c.m[2]), vd(c.m[1])), tope);
                retorno = d_de(ep);
                break;
            }
            case MONTANA: {
                vd p = carga(MS(0)), v = carga(MS(1)), p0 = en_f32(p), v0 = en_f32(v);
                v = v + ((acto - uno) * vd(0.001) + cos_(vd(3.0) * p) * vd(-0.0025));
                v = acota(v, vd(-0.07), vd(0.07));
                p = acota(p + v, vd(-1.2), vd(0.6));
                v = si((p == vd(-1.2)) & (v < cero), cero, v);
                fin = a32((p >= vd(0.5)) & (v >= cero));
                guarda(MS(0), p);
                guarda(MS(1), v);
                nuevo = fin | (ep >= vi((int32_t)c.m[0]));
                e = menor(si(a64(fin), e - gasto + vd(c.m[1]), e - gasto), tope);
                if (c.m[2] != 0.0) e = menor(e + vd(c.m[2]) * (potencial(en_f32(p), en_f32(v)) - potencial(p0, v0)), tope);
                retorno = -d_de(ep);
                break;
            }
            case ACROBOT: {
                vd y[4], k1[4], k2[4], k3[4], k4[4], z[4], tor = acto - uno;
                for (int i = 0; i < 4; i++) y[i] = carga(MS(i));
                double dt = 0.2, h = dt / 2.0, pi = 3.14159265358979323846;
                derivada(y, tor, k1);
                for (int i = 0; i < 4; i++) z[i] = y[i] + vd(h) * k1[i];
                derivada(z, tor, k2);
                for (int i = 0; i < 4; i++) z[i] = y[i] + vd(h) * k2[i];
                derivada(z, tor, k3);
                for (int i = 0; i < 4; i++) z[i] = y[i] + vd(dt) * k3[i];
                derivada(z, tor, k4);
                for (int i = 0; i < 4; i++) z[i] = y[i] + vd(dt / 6.0) * (k1[i] + vd(2.0) * k2[i] + vd(2.0) * k3[i] + k4[i]);
                z[0] = envolver(z[0]), z[1] = envolver(z[1]);
                z[2] = menor(mayor(z[2], vd(-4.0 * pi)), vd(4.0 * pi)), z[3] = menor(mayor(z[3], vd(-9.0 * pi)), vd(9.0 * pi));
                for (int i = 0; i < 4; i++) guarda(MS(i), z[i]);
                fin = a32(-cos_(z[0]) - cos_(z[1] + z[0]) > uno);
                nuevo = fin | (ep >= vi((int32_t)c.m[0]));
                e = menor(e - gasto + si(a64(fin), vd(c.m[1]), cero), tope);
                retorno = -d_de(ep);
                break;
            }
            case ATRAPAR: {
                vi pal = carga(MI(6)) + a, col = carga(MI(5)), fila = carga(MI(4)) + vi(1);
                pal = si(pal < vi(1), vi(0), pal - vi(1));
                pal = si(pal > vi(4), vi(4), pal);
                guarda(MI(6), pal);
                guarda(MI(4), fila);
                fin = nuevo = fila == vi(9);
                retorno = si(a64(pal == col), uno, vd(-1.0));
                e = menor(si(a64(fin), e - gasto + si(a64(pal == col), vd(c.m[0]), vd(-c.m[1])), e - gasto), tope);
                break;
            }
            default: pong(a, t_, e, gasto); return;
        }
        guarda(D(ENERGIA, 0), e);
        guarda(MI(1), si(nuevo, vi(0), ep));
        guarda(MI(2), si(nuevo, 1, 0));
        CARRILES(v, nuevo) {
            int32_t ahora = en(t_, v);
            anotar(v, 0.0, MI(3)[v], ahora, en(retorno, v), en_m(fin, v));
            MI(3)[v] = ahora;
            u64* r = azar(AZ_MUNDO, v);
            if (c.mundo == CARRO) {
                for (int i = 0; i < 4; i++) MS(i)[v] = entre(r, -0.05, 0.05);
            } else if (c.mundo == MONTANA) {
                MS(0)[v] = entre(r, -0.6, -0.4);
                MS(1)[v] = 0.0;
            } else if (c.mundo == ACROBOT) {
                for (int i = 0; i < 4; i++) MS(i)[v] = (double)(float)entre(r, -0.1, 0.1);
            } else {
                MI(4)[v] = 0;
                MI(5)[v] = entero(r, 5);
                MI(6)[v] = 2;
            }
        }
    }
    DENTRO_ static vd potencial(vd x, vd v) {
        const double g = 0.0025, min = -g / 3.0;
        vd meta = vd(g) * sen_(vd(3.0 * 0.5)) / vd(3.0);
        return (vd(g) * sen_(vd(3.0) * x) / vd(3.0) + vd(0.5) * v * v - vd(min)) / (meta - vd(min));
    }

    // m: 0 ancho, 1 alto, 2 radio, 3 v_paleta, 4 angulo_max, 5 giro_golpe, 6 pausa, 7 pago, 8 costo, 9 evolucion_desde, 10 nivel_max, 11 dv, 12 dl,
    // 13 sitios, 14 sitios_paleta, 15 paleta_min, 16 dominio_llegadas, 17 dominio_tasa, 18 v_pelota, 19 paleta
    DENTRO_ static double radianes(double g) { return g * (3.14159265358979323846 / 180.0); }
    DENTRO_ void sacar(mf m, vi t_) const {
        vd th = carga(MS(4));
        CARRILES(v, m) {
            u64* z = azar(AZ_MUNDO, v);
            double r = c.m[2];
            MS(1)[v] = entre(z, r, c.m[0] / 2.0);
            MS(2)[v] = entre(z, r, c.m[1] - r);
            pon(th, v, radianes(entre(z, -c.m[4], c.m[4])));
            MS(3)[v] = uniforme(z) < 0.5 ? 1.0 : -1.0;
            MI(4)[v] = 1;
            anotar(v, 1.0, en(t_, v), 0.0, 0.0, 0.0);
        }
        vd sen, cose, vel = carga(MS(5));
        sen_cos(th, sen, cose);
        md m_ = a64(m);
        guarda_si(m_, MS(3), carga(MS(3)) * vel * cose);
        guarda_si(m_, MS(4), vel * sen);
    }
    DENTRO_ void llegada(int v, int32_t t_, bool golpe) const {
        anotar(v, 2.0, t_, golpe, MI(7)[v], 0.0);
        if (c.m[9] <= 0.0 || t_ < (i64)c.m[9] || MI(7)[v] >= (i64)c.m[10]) return;
        MI(8)[v]++;
        MI(9)[v] += golpe;
        if (MI(8)[v] < (i64)c.m[16]) return;
        int golpes = MI(9)[v];
        bool domina = (double)golpes / (double)MI(8)[v] >= c.m[17];
        MI(8)[v] = MI(9)[v] = 0;
        if (!domina) return;
        double n = (double)++MI(7)[v], vel = c.m[18] * (1.0 + c.m[11] * n), l = c.m[19] - c.m[12] * n;
        l = c.m[15] > l ? c.m[15] : l;
        double k = vel / MS(5)[v], py = MS(0)[v];
        MS(3)[v] *= k, MS(4)[v] *= k;
        MS(5)[v] = vel, MS(6)[v] = l;
        py = py > l / 2.0 ? py : l / 2.0;
        MS(0)[v] = py < c.m[1] - l / 2.0 ? py : c.m[1] - l / 2.0;
        anotar(v, 3.0, t_, n, golpes, 0.0);
    }
    DENTRO_ void pong(vi a, vi t_, vd e, vd gasto) const {
        const vd ancho(c.m[0]), alto(c.m[1]), r(c.m[2]), dos(2.0), cero(0.0);
        vd h = carga(MS(6)) / dos;
        vd py = menor(mayor(carga(MS(0)) + (d_de(a) - vd(1.0)) * vd(c.m[3]), h), alto - h);
        guarda(MS(0), py);
        mf hay = carga(MI(4)) != vi(0);
        vi esp = carga(MI(6));
        esp = si(hay, esp, esp - vi(1));
        guarda(MI(6), esp);
        mf saca = no(hay) & (esp <= vi(0));
        if (alguno(saca)) sacar(saca, t_ - vi(1));
        md hay_ = a64(hay);
        vd vx = carga(MS(3)), vy = carga(MS(4)), bx = carga(MS(1)) + vx, by = carga(MS(2)) + vy;
        md abajo = by < r, arriba = by > alto - r;
        by = si(abajo, dos * r - by, si(arriba, dos * (alto - r) - by, by));
        vy = si(abajo | arriba, -vy, vy);
        md izq = bx < r, llega = no(izq) & (bx >= ancho - r) & (vx > cero) & hay_;
        bx = si(izq, dos * r - bx, bx);
        vx = si(izq, -vx, vx);
        md golpe = llega & (valor_abs(by - py) <= h + r), error = llega & no(golpe);
        bx = si(golpe, dos * (ancho - r) - bx, bx);
        mf g_ = a32(golpe), e_ = a32(error);
        if (alguno(g_)) {
            vd th = atan2_(vy, valor_abs(vx)), sen, cose, max_(radianes(c.m[4])), vel = carga(MS(5));
            CARRILES(v, g_) pon(th, v, en(th, v) + radianes(entre(azar(AZ_MUNDO, v), -c.m[5], c.m[5])));
            th = menor(mayor(th, -max_), max_);
            sen_cos(th, sen, cose);
            vx = si(golpe, -vel * cose, vx);
            vy = si(golpe, vel * sen, vy);
        }
        guarda_si(hay_, MS(1), bx);
        guarda_si(hay_, MS(2), by);
        guarda_si(hay_, MS(3), vx);
        guarda_si(hay_, MS(4), vy);
        guarda_si(e_, MI(4), vi(0));
        guarda_si(e_, MI(6), vi((int32_t)c.m[6]));
        mf ll = g_ | e_;
        CARRILES(v, ll) llegada(v, en(t_, v), en_m(g_, v));
        e = e - gasto;
        e = si(golpe, e + vd(c.m[7]), e);
        e = si(error, e - vd(c.m[8]), e);
        guarda(D(ENERGIA, 0), menor(e, vd(c.e_max)));
    }
#undef MS
#undef MI
