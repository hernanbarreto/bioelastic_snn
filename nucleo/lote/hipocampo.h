    // Va adentro de Vida (vida.h). El sueño de episodios: qué se guarda, cuándo se detecta el olvido y qué se repasa. Cada vida toca sus propios
    // recuerdos, así que esto va carril por carril; solo propagar lo que se sondea o se repasa va por paquetes.
#define SI(n) s<int32_t>(F_##n, v)
#define SZ(n) s<R>(F_##n, v)

    // ---- el índice: clave del giro -> episodio, con sondeo lineal
    DENTRO_ static uint32_t huella(Tira<const uint16_t> k, int n) {
        u64 h = 0xcbf29ce484222325ull;
        for (int i = 0; i < n; i++) {
            h = (h ^ k[i]) * 0x9e3779b97f4a7c15ull;
            h ^= h >> 29;
        }
        return (uint32_t)(h ^ (h >> 32));
    }
    DENTRO_ static bool misma(Tira<const uint16_t> a, Tira<const uint16_t> b_, int n) {
        for (int i = 0; i < n; i++)
            if (a[i] != b_[i]) return false;
        return true;
    }
    // El lugar de la clave en la tabla, o el vacío donde iría.
    DENTRO_ int lugar(int v, Tira<const uint16_t> clave) const {
        Tira<int32_t> t_ = SI(TABLA);
        Tira<uint16_t> todas = s<uint16_t>(F_EP_CLAVE, v);
        int n = (int)c.k_dg, tope = q.tabla - 1, i = (int)(huella(clave, n) & (uint32_t)tope);
        while (t_[i] && !misma(todas + (size_t)(t_[i] - 1) * n, clave, n)) i = (i + 1) & tope;
        return i;
    }
    DENTRO_ void borrar(int v, int i) const {
        Tira<int32_t> t_ = SI(TABLA);
        Tira<uint16_t> todas = s<uint16_t>(F_EP_CLAVE, v);
        int n = (int)c.k_dg, tope = q.tabla - 1, j = i;
        for (;;) {
            j = (j + 1) & tope;
            if (!t_[j]) break;
            int k = (int)(huella(todas + (size_t)(t_[j] - 1) * n, n) & (uint32_t)tope);
            if (((j - k) & tope) >= ((j - i) & tope)) {
                t_[i] = t_[j];
                i = j;
            }
        }
        t_[i] = 0;
    }

    // La expansión fija del giro: la de esta vida, o si es común, la del primer carril del grupo.
    DENTRO_ Tira<const float> giro_de(int v) const { return c.giro_comun ? Tira<const float>((const float*)(b + q.en[F_DG] * A)) : Tira<const float>(s<float>(F_DG, v)); }
    // Si alguno de los P que siguen pasa el corte, o con igual también lo alcanza. `n_dg` es múltiplo de P.
    DENTRO_ static bool hay_mayor(Tira<const float> a, float corte, bool igual) {
#ifdef LOTE_PLACA
        return a[0] > corte || (igual && a[0] == corte);
#else
        vf v = carga(a);
        return alguno(igual ? v >= vf(corte) : v > vf(corte));
#endif
    }
    // Las unidades activas del giro dentado, en orden: las k mayores; con un empate, el índice menor.
    DENTRO_ void clave_de(int v, Tira<const float> x) const {
        int n = (int)c.n_dg, k = (int)c.k_dg;
        Tira<float> act = s<float>(F_C_ACT, v), may = s<float>(F_C_MAY, v);
        Tira<uint16_t> sale = s<uint16_t>(F_C_CLAVE, v);
        giro(giro_de(v), x, n, q.ns, act);
        for (int i = 0; i < k; i++) may[i] = -INFINITY;
        float corte = -INFINITY, piso_ = -INFINITY;
#ifndef LOTE_PLACA
        if (k <= 16) {
            // de 16 columnas, cada una tiene un máximo: el menor de los 16 no pasa al corte, y lo que está por debajo no puede entrar
            vf m0(-INFINITY), m1(-INFINITY);
            for (int i = 0; i < n; i += 16) m0 = mayor(m0, carga(act + i)), m1 = mayor(m1, carga(act + i + (16 - P)));
            float t_[2 * P];
            guarda(t_, m0), guarda(t_ + P, m1);
            piso_ = INFINITY;
            for (int i = 0; i < 2 * P; i++) piso_ = t_[i] < piso_ ? t_[i] : piso_;
        }
#endif
        for (int b_ = 0; b_ < n; b_ += P)
            if (hay_mayor(act + b_, piso_ > corte ? piso_ : corte, true))
                for (int i = b_; i < b_ + P && i < n; i++)
                    if (act[i] > corte && act[i] >= piso_) {
                        int j = k - 1;
                        while (j > 0 && may[j - 1] < act[i]) may[j] = may[j - 1], j--;
                        may[j] = act[i];
                        corte = may[k - 1];
                    }
        int mayores = 0, hay = 0;
        for (int i = 0; i < k; i++) mayores += may[i] > corte;
        int quedan = k - mayores;
        for (int b_ = 0; b_ < n && hay < k; b_ += P)
            if (hay_mayor(act + b_, corte, true))
                for (int i = b_; i < b_ + P && i < n && hay < k; i++)
                    if (act[i] > corte || (act[i] == corte && quedan-- > 0)) sale[hay++] = (uint16_t)i;
    }

    DENTRO_ int abrir(int v, int clase) const {
        int32_t* n = I(N_ASAM, 0) + v;
        int i = *n;
        if (i >= c.max_asambleas) {
            // no entra: esta vida deja de valer y se corre en el núcleo
            I(ROTA, 0)[v] = 1;
            i--;
        } else {
            ++*n;
        }
        SI(AS_CLASE)[i] = clase;
        SI(AS_CONTEXTO)[i] = I(CONTEXTO, 0)[v];
        SI(AS_N)[i] = SI(AS_ULTIMA)[i] = SI(AS_OFRECIDOS)[i] = SI(AS_GUARDADOS)[i] = SI(AS_VALIDOS)[i] = SI(AS_HAY)[i] = 0;
        SZ(AS_D)[i] = SZ(AS_REF)[i] = SZ(AS_SONDA)[i] = SZ(AS_REAL)[i] = 0;
        SZ(AS_DEBIL)[i] = 1;
        Tira<R> mu = SZ(AS_MU) + (size_t)i * q.ns;
        for (int j = 0; j < q.ns; j++) mu[j] = 0;
        return i;
    }
    // Una muestra despierta: la percepción de ACT y el símbolo que le siguió. Verdadero si guardó un episodio.
    DENTRO_ bool observar(int v, int clase) const {
        int n = q.ns;
        Tira<float> x = s<float>(F_C_X, v);
        const float* e = F(ACT, 0) + v;
        for (int i = 0; i < n; i++) x[i] = e[i * A];
        int32_t* vig = I(N_VIGILIA, 0) + v;
        ++*vig;
        int i = I(ACTUAL, clase)[v] - 1;
        Tira<R> mus = SZ(AS_MU);
        if (i >= 0 && SI(AS_N)[i] >= c.n_min && SZ(AS_D)[i] > 0) {
            Tira<R> mu = mus + (size_t)i * n;
            R d = suma<R>(n, [=] FN_LAMBDA(int j) { return ((R)x[j] - mu[j]) * ((R)x[j] - mu[j]); }) / SZ(AS_D)[i];
            R* nov = Z(NOVEDAD, 0) + v;
            *nov += (R)(1.0 / 100.0) * (d - *nov);
            if (*nov > (R)c.theta_ctx) {
                I(CONTEXTO, 0)[v]++;
                I(ABIERTOS, 0)[v]++;
                for (int j = 0; j < 4; j++) I(ACTUAL, j)[v] = 0;
                *nov = 1;
                i = -1;
            }
        }
        if (i < 0) {
            i = abrir(v, clase);
            I(ACTUAL, clase)[v] = i + 1;
        }
        Tira<R> mu = mus + (size_t)i * n;
        R* d = &SZ(AS_D)[i];
        int n0 = SI(AS_N)[i], n1 = n0 + 1;
        SI(AS_N)[i] = n1;
        R b_ = (R)1 / (R)(n1 < c.n_max ? n1 : (int)c.n_max);
        b_ = b_ < (R)1 ? b_ : (R)1;
        auto lejos = [=] FN_LAMBDA(int j) { return ((R)x[j] - mu[j]) * ((R)x[j] - mu[j]); };
        R d2 = n0 > 0 ? suma<R>(n, lejos) : (R)0;
        for (int j = 0; j < n; j++) mu[j] += b_ * ((R)x[j] - mu[j]);
        if (n0 > 0) *d += b_ * (d2 - *d);
        else *d = suma<R>(n, lejos);
        SI(AS_ULTIMA)[i] = *vig;
        clave_de(v, x);
        int k = (int)c.k_dg, m = (int)c.por_asamblea;
        Tira<uint16_t> clave = s<uint16_t>(F_C_CLAVE, v), claves = s<uint16_t>(F_EP_CLAVE, v);
        Tira<uint8_t> ref = s<uint8_t>(F_EP_REF, v);
        Tira<int32_t> t_ = SI(TABLA);
        int l = lugar(v, clave);
        if (t_[l]) {
            int ep = t_[l] - 1;
            if (!ref[ep]) {
                if (s<uint8_t>(F_EP_Y, v)[ep] == clase) {
                    I(CONFIRMADOS, 0)[v]++;
                    return false;
                }
                ref[ep] = 1;
                I(REFUTADOS, 0)[v]++;
                SI(AS_VALIDOS)[ep / m]--;
            }
        }
        // guardarlo, por muestreo de reservorio; primero en el lugar de uno refutado
        int of = ++SI(AS_OFRECIDOS)[i], ini = i * m, ep;
        if (SI(AS_GUARDADOS)[i] < m) {
            ep = ini + SI(AS_GUARDADOS)[i]++;
            SI(AS_VALIDOS)[i]++;
        } else {
            int j = 0;
            while (j < m && !ref[ini + j]) j++;
            if (j < m) {
                SI(AS_VALIDOS)[i]++;
            } else {
                j = entero(azar(AZ_EPISODIOS, v), (uint32_t)of);
                if (j >= m) return false;
            }
            ep = ini + j;
            int viejo = lugar(v, claves + (size_t)ep * k);
            if (t_[viejo] == ep + 1) borrar(v, viejo);
        }
        I(GUARDADOS, 0)[v]++;
        Tira<uint8_t> ex = s<uint8_t>(F_EP_X, v) + (size_t)ep * n;
        for (int j = 0; j < n; j++) {
            double y = (double)x[j] * 255.0;
            ex[j] = (uint8_t)(int)((y + 4503599627370496.0) - 4503599627370496.0);
        }
        s<uint8_t>(F_EP_Y, v)[ep] = (uint8_t)clase;
        ref[ep] = 0;
        for (int j = 0; j < k; j++) claves[(size_t)ep * k + j] = clave[j];
        t_[lugar(v, clave)] = ep + 1;
        return true;
    }
    DENTRO_ void error_real(int v, int clase, R e) const {
        int i = I(ACTUAL, clase)[v] - 1;
        if (i < 0) return;
        R* r = &SZ(AS_REAL)[i];
        *r = SI(AS_HAY)[i] & 4 ? *r + (R)0.1 * (e - *r) : e;
        SI(AS_HAY)[i] |= 4;
    }
    DENTRO_ bool madura(int v, int i) const { return SI(AS_N)[i] >= c.n_min && SI(AS_VALIDOS)[i] > 0; }
    // El episodio que ocupa el lugar j entre los no refutados de la asamblea i.
    DENTRO_ int valido(int v, int i, int j) const {
        Tira<uint8_t> ref = s<uint8_t>(F_EP_REF, v) + (size_t)i * c.por_asamblea;
        int e = 0;
        for (;; e++)
            if (!ref[e] && j-- == 0) return i * (int)c.por_asamblea + e;
    }
    DENTRO_ void leer(int v, int ep, float* e) const {
        Tira<uint8_t> x = s<uint8_t>(F_EP_X, v) + (size_t)ep * q.ns;
        for (int i = 0; i < q.ns; i++) e[i * A + v] = (float)((double)x[i] / 255.0);
    }

    // m episodios para repasar, con más probabilidad los de las asambleas más débiles. Falso si no hay nada.
    DENTRO_ bool generar(int v, int m) const {
        Tira<int32_t> lista = SI(C_LISTA), eleg = SI(C_ELEG), epi = SI(C_EPI), clase = SI(C_CLASE);
        Tira<R> cdf = SZ(C_CDF), debil = SZ(AS_DEBIL);
        int n = 0, na = I(N_ASAM, 0)[v];
        for (int i = 0; i < na; i++)
            if (madura(v, i)) lista[n++] = i;
        if (!n) return false;
        R total = suma<R>(n, [=] FN_LAMBDA(int j) { return debil[lista[j]] + (R)0.05; }), a = 0;
        for (int j = 0; j < n; j++) {
            R p = (debil[lista[j]] + (R)0.05) / total;
            a = j == 0 ? p : a + p;
            cdf[j] = a;
        }
        for (int j = 0; j < n; j++) cdf[j] /= a;
        for (int r = 0; r < m; r++) {
            R u = (R)uniforme(azar(AZ_HIP, v));
            int lo = 0, hi = n;
            while (lo < hi) {
                int me = (lo + hi) / 2;
                if (cdf[me] <= u) lo = me + 1;
                else hi = me;
            }
            eleg[r] = lo < n ? lo : n - 1;
        }
        for (int j = 0; j < n; j++)
            for (int r = 0; r < m; r++)
                if (eleg[r] == j) {
                    int i = lista[j];
                    epi[r] = valido(v, i, entero(azar(AZ_HIP, v), (uint32_t)SI(AS_VALIDOS)[i]));
                    clase[r] = SI(AS_CLASE)[i];
                }
        return true;
    }

    // ---- la vigilancia: la red sondea lo que ya no aparece
    // El error de la corteza en unos episodios de la asamblea cual[v], en los carriles de m. Devuelve su media.
    DENTRO_ vr sonda(mf m, vi cual, vd& gasto) const {
        int n = (int)c.muestras;
        CARRILES(v, m) {
            int i = en(cual, v);
            Tira<int32_t> epi = SI(C_EPI);
            for (int r = 0; r < n; r++) epi[r] = entero(azar(AZ_VIGILANCIA, v), (uint32_t)SI(AS_VALIDOS)[i]);
            for (int r = 0; r < n; r++) epi[r] = valido(v, i, epi[r]);
        }
        vi clase(0);
        CARRILES(v, m) pon(clase, v, SI(AS_CLASE)[en(cual, v)]);
        float* e = F(T_E, 0);
        R* errores = Z(T_ERRORES, 0);
        for (int r = 0; r < n; r++) {
            CARRILES(v, m) leer(v, SI(C_EPI)[r], e);
            propagar(e);
            gasto = gasto + si(a64(m), spikes(e), vd(0.0));
            guarda(EN(errores, r), error_de(e, clase));
        }
        const R* er = errores;
        vr media = suma<vr>(n, [=] FN_LAMBDA(int i) { return carga(EN(er, i)); }) / vr((R)n);
        CARRILES(v, m) {
            int i = en(cual, v);
            I(V_MUESTRAS, 0)[v] += n;
            SZ(AS_DEBIL)[i] += (R)0.1 * (en(media, v) - SZ(AS_DEBIL)[i]);
        }
        return media;
    }
    DENTRO_ bool fiel(int v) const { return !I(HAY_BRECHA, 0)[v] || Z(BRECHA, 0)[v] <= (R)c.margen_fiel; }
    DENTRO_ R medir_necesidad(int v, Tira<const int32_t> l, int n) const {
        if (!n) return 0;
        Tira<R> so = SZ(AS_SONDA), re = SZ(AS_REF);
        return suma<R>(n, [=] FN_LAMBDA(int j) {
                   R d = so[l[j]] - re[l[j]];
                   return d > (R)0 ? d : (R)0;
               }) / (R)n;
    }
    DENTRO_ void cobrar_sonda(vd gasto, vd& spk) const {
        spk = spk + gasto;
        cuenta(Q_spk_aprender, gasto);
        cuenta(Q_spk_sonda, gasto);
    }
    // En los carriles de m toca sondear. La que encuentra olvido enciende la alarma.
    DENTRO_ void sondear(mf m, vd& spk) const {
        cuenta(Q_sondas, uno_si(m));
        m = m & (carga(I(ALARMA, 0)) == vi(0));
        if (!alguno(m)) return;
        vd gasto(0.0);
        vi cual(0), cuantas(0);
        mf hay = no(m) & m;
        CARRILES(v, m) {
            I(V_SONDAS, 0)[v]++;
            Tira<int32_t> lista = SI(C_LISTA);
            int n = 0, na = I(N_ASAM, 0)[v], t_ = I(N_VIGILIA, 0)[v];
            for (int i = 0; i < na; i++)
                if (madura(v, i) && t_ - SI(AS_ULTIMA)[i] < c.n_ausente) lista[n++] = i;
            if (n) {
                pon(cual, v, lista[entero(azar(AZ_VIGILANCIA, v), (uint32_t)n)]);
                pon_m(hay, v, true);
            }
        }
        if (alguno(hay)) {
            vr e = sonda(hay, cual, gasto);
            CARRILES(v, hay) {
                int i = en(cual, v);
                R r = SI(AS_HAY)[i] & 1 ? SZ(AS_REF)[i] + (R)0.5 * (en(e, v) - SZ(AS_REF)[i]) : en(e, v);
                SZ(AS_REF)[i] = SZ(AS_SONDA)[i] = r;
                SI(AS_HAY)[i] |= 3;
                if (SI(AS_HAY)[i] & 4) {
                    R g = en(e, v) - SZ(AS_REAL)[i], *br = Z(BRECHA, 0) + v;
                    *br = I(HAY_BRECHA, 0)[v] ? *br + (R)0.1 * (g - *br) : g;
                    I(HAY_BRECHA, 0)[v] = 1;
                }
            }
        }
        CARRILES(v, m) {
            Tira<int32_t> lista = SI(C_LISTA), aus = SI(C_AUS);
            int n = 0, na = I(N_ASAM, 0)[v], t_ = I(N_VIGILIA, 0)[v], tope = (int)c.max_ausentes;
            if (fiel(v))
                for (int i = 0; i < na; i++)
                    if (madura(v, i) && t_ - SI(AS_ULTIMA)[i] >= c.n_ausente && (SI(AS_HAY)[i] & 1)) lista[n++] = i;
            if (n > tope) {
                // sin reposición, como `choice`: Floyd y mezcla
                u64* r = azar(AZ_VIGILANCIA, v);
                int k = 0;
                for (int j = n - tope; j < n; j++) {
                    int x = entero(r, (uint32_t)j + 1);
                    for (int i = 0; i < k; i++)
                        if (aus[i] == x) {
                            x = j;
                            break;
                        }
                    aus[k++] = x;
                }
                for (int i = tope - 1; i > 0; i--) {
                    int j = entero(r, (uint32_t)i + 1), x = aus[i];
                    aus[i] = aus[j], aus[j] = x;
                }
                for (int i = 0; i < tope; i++) aus[i] = lista[aus[i]];
                n = tope;
            } else {
                for (int i = 0; i < n; i++) aus[i] = lista[i];
            }
            pon(cuantas, v, n);
        }
        for (int j = 0; j < c.max_ausentes; j++) {
            mf sigue = m & (vi(j) < cuantas);
            if (!alguno(sigue)) break;
            CARRILES(v, sigue) pon(cual, v, SI(C_AUS)[j]);
            vr e = sonda(sigue, cual, gasto);
            CARRILES(v, sigue) {
                int i = en(cual, v);
                R* o = &SZ(AS_SONDA)[i];
                *o = SI(AS_HAY)[i] & 2 ? *o + (R)0.5 * (en(e, v) - *o) : en(e, v);
                SI(AS_HAY)[i] |= 2;
            }
        }
        CARRILES(v, m) {
            int n = en(cuantas, v);
            Tira<int32_t> aus = SI(C_AUS);
            I(V_AUSENTES, 0)[v] += n;
            R ne = medir_necesidad(v, aus, n);
            Z(NECESIDAD, 0)[v] = ne;
            if (n > 0 && ne >= (R)c.theta_on) {
                for (int i = 0; i < n; i++) SI(L_ALARMA)[i] = aus[i];
                I(N_ALARMA, 0)[v] = n;
                I(V_ALARMAS, 0)[v]++;
                D(CUENTA, Q_alarmas)[v] += 1.0;
                I(ALARMA, 0)[v] = 1;
                I(REP_ALARMA, 0)[v] = 0;
            }
        }
        cobrar_sonda(gasto, spk);
    }
    // Un paso dormida, en los carriles de m: repasa episodios con la misma plasticidad que la vigilia.
    DENTRO_ void dormir_paso(mf m, vd& spk, vd& syn) const {
        cuenta(Q_pasos_dormido, uno_si(m));
        vi pend = carga(I(PENDIENTES, 0)), cuantos = si(pend < vi((int32_t)c.repasos_por_paso), pend, vi((int32_t)c.repasos_por_paso));
        mf hay = m;
        CARRILES(v, m) if (!fiel(v) || !generar(v, en(cuantos, v))) {
            pon_m(hay, v, false);
            I(PENDIENTES, 0)[v] = 0;
        }
        float* e = F(T_E, 0);
        R* errores = Z(T_ERRORES, 0);
        for (int r = 0; r < c.repasos_por_paso; r++) {
            mf sigue = hay & (vi(r) < cuantos);
            if (!alguno(sigue)) break;
            vi clase(0);
            CARRILES(v, sigue) {
                leer(v, SI(C_EPI)[r], e);
                pon(clase, v, SI(C_CLASE)[r]);
            }
            propagar(e);
            vd sp = spikes(e), sy(0.0);
            guarda(EN(errores, r), error_de(e, clase));
            deltas(e, clase, F(T_D, 0));
            plasticidad(sigue, e, false, no(m) & m, sp, sy);
            sp = si(a64(sigue), sp, vd(0.0));
            spk = spk + sp;
            syn = syn + sy;
            cuenta(Q_spk_aprender, sp);
            cuenta(Q_spk_sueno, sp);
            cuenta(Q_syn_sueno, sy);
        }
        mf revisa = no(m) & m;
        CARRILES(v, hay) {
            int k = en(cuantos, v);
            for (int r = 0; r < k; r++) {
                R* de = &SZ(AS_DEBIL)[SI(C_LISTA)[SI(C_ELEG)[r]]];
                *de += (R)0.1 * (errores[r * A + v] - *de);
            }
            D(CUENTA, Q_repasos)[v] += (double)k;
            I(REP_ALARMA, 0)[v] += k;
            if ((I(PENDIENTES, 0)[v] -= k) <= 0) pon_m(revisa, v, true);
        }
        if (!alguno(revisa)) return;
        // terminó el rato: ¿se reparó lo que dio la alarma?
        vd gasto(0.0);
        vi cual(0), n_al = carga(I(N_ALARMA, 0));
        for (int j = 0; j < c.max_ausentes; j++) {
            mf sigue = revisa & (vi(j) < n_al);
            if (!alguno(sigue)) break;
            mf puede = sigue;
            CARRILES(v, sigue) {
                int i = SI(L_ALARMA)[j];
                pon(cual, v, i);
                if (SI(AS_VALIDOS)[i] <= 0) pon_m(puede, v, false);
            }
            if (!alguno(puede)) continue;
            vr er = sonda(puede, cual, gasto);
            CARRILES(v, puede) {
                R* o = &SZ(AS_SONDA)[en(cual, v)];
                *o += (R)0.5 * (en(er, v) - *o);
            }
        }
        CARRILES(v, revisa) {
            Tira<int32_t> al = SI(L_ALARMA);
            int n = I(N_ALARMA, 0)[v];
            R ne = medir_necesidad(v, al, n);
            Z(NECESIDAD, 0)[v] = ne;
            if (ne <= (R)c.theta_off) {
                I(ALARMA, 0)[v] = 0;
            } else if (I(REP_ALARMA, 0)[v] >= c.max_repasos) {
                if (ne >= (R)c.theta_on) {
                    // lo que el sueño no reparó se acepta como cambiado
                    for (int j = 0; j < n; j++) {
                        R *re = &SZ(AS_REF)[al[j]], so = SZ(AS_SONDA)[al[j]];
                        *re = so > *re ? so : *re;
                    }
                    I(V_HABITUACIONES, 0)[v]++;
                }
                I(ALARMA, 0)[v] = 0;
            }
            I(PENDIENTES, 0)[v] = 0;
            I(HAY_PREVIO, 0)[v] = 0;
        }
        cobrar_sonda(gasto, spk);
    }
#undef SI
#undef SZ
