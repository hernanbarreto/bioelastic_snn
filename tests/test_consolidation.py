"""Consolidación, corrección y refuerzo: dos sistemas (CLS), esquemas, reconsolidación,
autoexamen espaciado y sueño."""
import numpy as np

from bioelastic import BioElasticNet, Cortex, Readout


def _blob(rng, c):
    img = 0.05 * rng.random((8, 8, 1)).astype(np.float32)
    y, x = divmod(c, 2)
    img[y * 4:y * 4 + 4, x * 4:x * 4 + 4, 0] += rng.uniform(0.6, 1.0, (4, 4)).astype(np.float32)
    return np.clip(img, 0, 1)


def _cortex(**kw):
    return Cortex((8, 8, 1), 4, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                  heads=[dict(source="input", episodic=True)], projection=dict(source="all"),
                  **{"replay": 1.0, "joint": False, **kw})


# ---------------------------------------------------------------- F1: dos sistemas
def test_episode_records_label_time_context_and_follow_swap_remove():
    rng = np.random.default_rng(0)
    D = 30
    net = BioElasticNet(D, 3, episodic=True, layer=dict(theta=0.99, fan_in=8))
    for i in range(280):                               # casi todas novedosas: crece la capacidad
        net.context_tag = i % 5
        x = np.zeros(D, dtype=np.float32); x[rng.choice(D, 10, replace=False)] = rng.uniform(0.2, 1.0, 10)
        net.step(x, i % 3)
    L, ep = net.layer, net.ep
    n = L.n
    assert n > 256 and len(ep["y"]) >= n
    assert set(np.unique(ep["y"][:n])) <= {0, 1, 2} and (ep["ctx"][:n] >= 0).all()
    e = net.episodes[:n].astype(np.float32)
    assert np.allclose(ep["norm"][:n], np.linalg.norm(e, axis=1) / 255.0, rtol=1e-5)
    last = {k: v[n - 1] for k, v in ep.items()}
    L.remove(2)                                        # la última pasa a la 2, con sus campos
    assert all(ep[k][2] == last[k] for k in ep)
    back = BioElasticNet.from_state(net.state())
    for k in ep:
        assert np.array_equal(back.ep[k][:L.n], ep[k][:L.n])


def test_stored_label_does_not_drift_with_the_readout():
    net = BioElasticNet(10, 3, episodic=True)
    x = np.zeros(10, dtype=np.float32); x[[1, 4, 7]] = [1.0, 0.8, 0.6]
    net.step(x, 0)
    net.readout.W[:, 0] = [0.0, 0.0, 2.0]               # la lectura derivó hacia la clase 2
    assert net.labels(stored=False)[0] == 2 and net.labels(stored=True)[0] == 0


def test_recall_returns_the_most_similar_episodes():
    rng = np.random.default_rng(1)
    D = 40
    net = BioElasticNet(D, 4, episodic=True, layer=dict(theta=0.95))
    X = []
    for i in range(40):
        x = np.zeros(D, dtype=np.float32); x[rng.choice(D, 8, replace=False)] = rng.uniform(0.3, 1.0, 8)
        X.append(x); net.step(x, i % 4)
    q = X[7]; idx = np.flatnonzero(q); j7 = int(np.flatnonzero(net.ep["t"][:net.layer.n] == 8)[0])
    ids, sim = net.recall(idx, q[idx], k=5)
    assert ids[0] == j7 and sim[0] > 0.99 and np.all(np.diff(sim) <= 1e-7)


def test_gate_consults_the_store_only_when_the_slow_system_is_unsure():
    rng = np.random.default_rng(3)
    net = _cortex(recall="gate", recall_margin=0.5)
    for _ in range(300):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    sure, unsure = 0, 0
    for _ in range(60):
        c = int(rng.integers(4))
        r0 = net.recalls
        net.forward(_blob(rng, c))
        parts = net.parts()
        S = parts["slow"]
        e = np.exp((S - S.max()) / net.temperature); q = np.sort(e / e.sum())
        if q[-1] - q[-2] >= 0.5:                       # seguro: responde sólo el lento
            assert net.recalls == r0 and np.array_equal(net._V, S); sure += 1
        else:                                          # inseguro: lento + episodios recuperados
            assert net.recalls == r0 + 1
            assert np.allclose(net._V, S + parts["fast"]) and np.isclose(parts["fast"].sum(), 1.0)
            unsure += 1
    assert sure > 0
    always = _cortex(recall="always")
    for _ in range(50):
        c = int(rng.integers(4)); always.step(_blob(rng, c), c)
    assert always.recalls >= 49                        # (en el primer paso el almacén está vacío)


def test_recall_off_is_the_default_and_leaves_inference_unchanged():
    rng = np.random.default_rng(4)
    a, b = _cortex(), _cortex(recall="off", stored_labels=False)
    for _ in range(150):
        c = int(rng.integers(4)); x = _blob(rng, c)
        assert a.step(x, c) == b.step(x, c)
    assert np.array_equal(a._V, b._V) and a.recalls == 0


def test_replay_with_stored_labels_uses_the_label_of_the_episode():
    rng = np.random.default_rng(5)
    net = _cortex(stored_labels=True)
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    n = mem.layer.n
    mem.readout.W[:, :n] = mem.readout.W[::-1, :n]      # todas las lecturas derivaron
    seen = []
    learn = net.proj.learn
    net.proj.learn = lambda idx, h, c, p=None, replay=False, **kw: (seen.append(c) if replay else None,
                                                                   learn(idx, h, c, p=p, replay=replay, **kw))
    for _ in range(40):
        net._replay_one()
    assert seen and set(seen) <= set(np.unique(mem.ep["y"][:mem.layer.n]))
    assert set(np.unique(mem.labels(True))) == set(np.unique(mem.ep["y"][:mem.layer.n]))


def test_slow_system_can_learn_from_its_own_error():
    rng = np.random.default_rng(17)
    nets = {m: _cortex(replay=0.0, slow_error=m) for m in ("joint", "own")}
    xs = [(_blob(rng, c), int(c)) for c in rng.integers(4, size=120)]
    for net in nets.values():
        for x, c in xs[:100]:
            net.step(x, c)
    own = nets["own"]
    x, c = xs[100]
    own.forward(x)
    S = own.proj.potentials(*own._pv)
    e = np.exp((S - S.max()) / own.temperature)
    ref = own.proj.W.copy()
    err = (own.proj.lr * (np.eye(4)[c] - e / e.sum()))[:, None].astype(np.float32)
    if own.proj.mu is not None:                         # lectura centrada (por defecto): W (h - mu)
        ref[:, :own.proj.n] -= err * own.proj.mu[None, :own.proj.n]
    ref[:, own._pv[0]] += err * own._pv[1][None, :]
    own.teach(c)
    assert np.allclose(own.proj.W, ref, atol=1e-6)      # error del lento solo, sin el voto de la memoria
    j = nets["joint"]
    assert not np.array_equal(j.proj.W, own.proj.W)


def test_cortex_with_two_systems_saves_and_loads(tmp_path):
    rng = np.random.default_rng(6)
    net = _cortex(recall="gate", stored_labels=True)
    for _ in range(120):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net.save(tmp_path / "n.npz")
    back = Cortex.load(tmp_path / "n.npz")
    assert back.recall == "gate" and back.stored_labels
    x = _blob(rng, 2)
    assert back.forward(x) == net.forward(x) and np.allclose(back._V, net._V)


# ---------------------------------------------------------------- F2: esquemas
def test_schema_measure_has_no_effect_and_fit_is_a_fraction():
    rng = np.random.default_rng(7)
    a, b = _cortex(), _cortex(schema="measure", schema_known=5)
    fits = []
    for _ in range(200):
        c = int(rng.integers(4)); x = _blob(rng, c)
        assert a.step(x, c) == b.step(x, c)
        fits.append(b.fit)
    assert np.array_equal(a.proj.W, b.proj.W) and a.heads[0].layer.n == b.heads[0].layer.n
    f = np.array(fits[50:])
    assert np.all((f >= 0) & (f <= 1)) and b.reliability > 0.5 and b.assimilated == 0
    cov, rel, conf = b.fit_parts
    assert 0 <= cov <= 1 and 0 <= conf <= 1


def test_schema_gate_assimilates_fitting_items_without_neurogenesis():
    rng = np.random.default_rng(8)
    net = _cortex(schema="gate", schema_fit=0.3, schema_boost=4.0, schema_known=5)
    for _ in range(300):
        c = int(rng.integers(3)); net.step(_blob(rng, c), c)     # esquema: clases 0-2
    assert net.reliability > 0.6 and net.assimilated > 0
    mem = net.heads[0]
    # un ítem que encaja: se asimila con tasa x4 y no crea neurona
    for _ in range(50):
        c = int(rng.integers(3)); x = _blob(rng, c)
        net.forward(x)
        W0 = net.proj.W.copy(); n0 = mem.layer.n; a0 = net.assimilated
        replay, net.replay = net.replay, 0.0                       # aislar el aprendizaje directo
        net.teach(c)
        net.replay = replay
        if net.assimilated > a0:
            assert mem.layer.n == n0
            break
    else:
        raise AssertionError("ningún ítem encajó")
    assert np.abs(net.proj.W - W0).sum() > 0                     # el lento sí aprendió (x4, ver abajo)
    # sin esquema fiable no se asimila: la clase nueva queda en el almacén
    net.reliability = 0.0
    n0 = mem.layer.n; a0 = net.assimilated
    for _ in range(20):
        net.step(_blob(rng, 3), 3)
    assert net.assimilated == a0 and mem.layer.n > n0


def test_lr_scale_multiplies_the_readout_update():
    idx = np.array([0, 1]); h = np.array([0.6, 0.8], dtype=np.float32)
    a, b = Readout(3, consolidation=0.0), Readout(3, consolidation=0.0)
    for r in (a, b):
        r.add_input(cls=0); r.add_input(cls=1)
    p = np.array([0.5, 0.3, 0.2])
    a.learn(idx, h, 2, p=p); b.learn(idx, h, 2, p=p, lr_scale=4.0)
    W0 = np.zeros((3, 2), dtype=np.float32); W0[0, 0] = 1.0; W0[1, 1] = 1.0
    assert np.allclose(b.W[:, :2] - W0, 4.0 * (a.W[:, :2] - W0), atol=1e-6)
    c = Readout(3, consolidation=0.0); c.add_input(cls=0)
    c.learn(np.array([0]), np.ones(1, dtype=np.float32), 1, lr_scale=0.0)
    assert c.W[1, 0] == 0.0 and c.t == 1                         # sin cambio, pero cuenta como actividad


def test_adaptive_separation_relaxes_with_class_use():
    a = np.zeros(60, dtype=np.float32); a[:20] = 1.0
    b = a.copy(); b[14:20] = 0.0; b[20:26] = 1.0
    rng = np.random.default_rng(0)
    nets = {r: BioElasticNet(60, 2, separation=0.05, separation_relax=r, layer=dict(theta=0.6))
            for r in (0.0, 5.0)}
    for net in nets.values():
        for _ in range(20):
            net.step(np.clip(a + 0.05 * rng.random(60), 0, 1).astype(np.float32), 0)
        net._uses[1] = 50.0                            # la clase 1 ya está establecida
        n0 = net.layer.n
        net.step(np.clip(b + 0.05 * rng.random(60), 0, 1).astype(np.float32), 1)
        net.vig_new = net.layer.vig[n0] if net.layer.vig is not None and net.layer.n > n0 else 0.0
    assert nets[5.0].vig_new < nets[0.0].vig_new


# ---------------------------------------------------------------- F3: reconsolidación
def _consolidated(lock=5.0, **kw):
    r = Readout(3, consolidation=0.0, recon_lock=lock, **kw)
    for c in range(3):
        r.add_input(cls=c)
    h = np.ones(1, dtype=np.float32)
    for _ in range(int(lock) + 3):                     # cada entrada aprende su clase hasta bloquearse
        for c in range(3):
            r.learn(np.array([c]), h, c)
    assert (r.count[:3] >= lock).all()
    return r


def test_reconsolidation_without_prediction_error_changes_nothing():
    r = _consolidated()
    W0 = r.W.copy(); o0 = r.opened
    idx = np.array([0]); h = np.ones(1, dtype=np.float32)
    for _ in range(20):                                # recuperación correcta y sin sorpresa
        p = r.probs(r.potentials(idx, h))
        assert int(np.argmax(p)) == 0
        r.learn(idx, h, 0)
    assert np.array_equal(r.W, W0) and r.opened == o0 and r.blocked >= 20


def test_reconsolidation_with_error_updates_only_the_retrieved_memory_and_relocks():
    r = _consolidated(recon_window=1, recon_rate=1.0)
    W0 = r.W.copy()
    idx = np.array([0]); h = np.ones(1, dtype=np.float32)
    r.learn(idx, h, 1)                                 # error: la entrada 0 predice 0, el objetivo es 1
    assert r.opened == 1 and r.relearned == 1
    d = r.W - W0
    assert d[1, 0] > 0 and d[0, 0] < 0 and d[2, 0] == 0.0   # sólo filas del error (objetivo y predicha)
    assert np.array_equal(r.W[:, 1:], W0[:, 1:])       # lo vecino (otras entradas) no cambia
    W1 = r.W.copy()
    p = r.probs(r.potentials(idx, h))
    if int(np.argmax(p)) == 1:                         # si ya predice 1 y sin sorpresa: re-consolidada
        r.learn(idx, h, 1)
        assert np.array_equal(r.W, W1)


def test_free_inputs_learn_normally_and_surprise_opens_the_window():
    r = Readout(2, consolidation=0.0, recon_lock=3.0, recon_kappa=1.5)
    r.add_input(cls=0)
    h = np.ones(1, dtype=np.float32); idx = np.array([0])
    plain = Readout(2, consolidation=0.0); plain.add_input(cls=0)
    for _ in range(3):                                 # antes del bloqueo: igual que sin reconsolidación
        r.learn(idx, h, 0); plain.learn(idx, h, 0)
    assert np.array_equal(r.W[:, :1], plain.W[:, :1])
    for _ in range(30):                                # media de sorpresa baja
        r.learn(idx, h, 0)
    o = r.opened
    p = np.array([0.55, 0.45])                         # acierta pero con mucha más sorpresa que su media
    r.learn(idx, h, 0, p=p)
    assert r.opened == o + 1


def test_labile_state_follows_swap_remove():
    r = Readout(2, recon_lock=1.0)
    for c in (0, 1, 0):
        r.add_input(cls=c)
    r.labile_until[:3] = [5, 6, 7]
    r.remove_input(0, 2)
    assert r.labile_until[0] == 7 and r.n == 2


def test_prototype_lock_skips_ltp_only_when_the_area_was_right():
    rng = np.random.default_rng(9)
    net = BioElasticNet(20, 2, recon_lock=3)
    a = np.zeros(20, dtype=np.float32); a[:6] = 1.0
    for _ in range(10):
        net.step(np.clip(a + 0.05 * rng.random(20), 0, 1).astype(np.float32), 0)
    assert net.locked_skips > 0
    j = 0
    w0 = net.layer.w[j].copy()
    net.step(np.clip(a + 0.05 * rng.random(20), 0, 1).astype(np.float32), 0)
    assert np.array_equal(net.layer.w[j], w0)          # acierto: el prototipo consolidado no se mueve


# ---------------------------------------------------------------- F4: autoexamen espaciado
def test_active_replay_learns_only_from_errors_and_spends_the_same_budget():
    rng = np.random.default_rng(10)
    xs = [(_blob(rng, c), c) for c in rng.integers(4, size=200)]
    nets = {m: _cortex(replay=2.0, stored_labels=True, replay_mode=m, spacing="expanding", space_base=20)
            for m in ("passive", "active")}
    for m, net in nets.items():
        for x, c in xs:
            net.step(x, int(c))
    assert nets["passive"].replays == nets["active"].replays   # mismo presupuesto
    act = nets["active"]
    assert act.tests == act.replays and 0 < act.test_errors < act.tests
    mem = act.heads[0]
    ep = mem.ep; n = mem.layer.n
    tested = ep["tests"][:n] > 0
    assert tested.any() and np.all(ep["gap"][:n][tested] >= 20)
    # un examen que acierta no cambia la proyección; uno que falla sí
    W0 = act.proj.W.copy(); e0 = act.test_errors
    act._replay_scheduled()
    assert (act.test_errors > e0) == (not np.array_equal(act.proj.W, W0))


def test_spacing_expands_or_keeps_the_interval_and_forgetting_gets_priority():
    rng = np.random.default_rng(11)
    for spacing, gaps in (("equal", (30, 30, 30)), ("expanding", (60, 120, 120))):
        net = _cortex(replay=0.0, stored_labels=True, replay_mode="active", spacing=spacing,
                      space_base=30, space_factor=2.0)
        for _ in range(150):
            c = int(rng.integers(4)); net.step(_blob(rng, c), c)
        mem = net.heads[0]; ep = mem.ep; n = mem.layer.n
        net.proj.learn = lambda *a, **k: None          # el examen no cambia nada: resultados estables
        lab = net._labels(mem)
        passing = []
        for j in range(n):                             # recuerdos que el lento ya acierta
            idx, h, _ = net._reactivate(mem.episode(j), "input")
            if int(np.argmax(net.proj.potentials(idx, h))) == lab[j]:
                passing.append(j)
        j = passing[0]
        ep["due"][:n] = 10 ** 9; ep["fail"][:n] = 0.0
        ep["due"][j] = net._steps; ep["gap"][j] = 30.0; ep["ok"][j] = 1
        net._replay_scheduled()                        # vencido y acierta
        assert ep["gap"][j] == gaps[0] and ep["due"][j] == net._steps + gaps[0]
        net._steps = int(ep["due"][j])
        net._replay_scheduled()                        # vencido otra vez
        assert ep["gap"][j] == gaps[1]
        net._replay_scheduled()                        # adelantado (nada vencido): no se estira
        assert ep["gap"][j] == gaps[2]
        # un recuerdo que se sabía y falla pasa adelante de todos los vencidos
        k = passing[1]
        ep["due"][:n] = net._steps - 5; ep["gap"][:n] = 30.0
        ep["fail"][:n] = 0.0; ep["fail"][k] = 1.0
        assert net._pick_scheduled(mem, lab) == k


def test_contrast_replay_only_touches_the_two_competing_rows_and_only_on_failure():
    rng = np.random.default_rng(12)
    net = _cortex(replay=2.0, replay_focus="confusion", confusion_p=0.0, replay_contrast=True,
                  stored_labels=True)
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    assert net.tests > 0 and net.directed > 0
    mem = net.heads[0]
    j = 0; x = mem.episode(j); c = int(mem.ep["y"][j]); rival = (c + 1) % 4
    W0 = net.proj.W.copy(); e0 = net.test_errors
    net.active_margin = 2.0                            # imposible de superar: siempre aprende
    net._contrast(x, c, "input", rival)
    changed = np.flatnonzero(np.abs(net.proj.W - W0).sum(axis=1) > 0)
    assert net.test_errors == e0 + 1 and set(changed) <= {c, rival} and len(changed)
    net.active_margin = -2.0                           # siempre aprueba: no cambia nada
    W1 = net.proj.W.copy()
    net._contrast(x, c, "input", rival)
    assert np.array_equal(net.proj.W, W1)


# ---------------------------------------------------------------- F5: sueño
def test_sleep_in_micro_phases_never_blocks_a_step_and_spends_its_budget():
    rng = np.random.default_rng(13)
    net = _cortex(replay=1.0, stored_labels=True, sleep_every=50, sleep_replays=30, sleep_micro=3)
    per_step = []
    for _ in range(200):
        c = int(rng.integers(4)); x = _blob(rng, c)
        r0, s0 = net.replays, net.sleep_replays
        assert isinstance(net.step(x, c), int)         # responde y aprende en cada paso
        per_step.append(net.sleep_replays - s0)
    assert max(per_step) <= 3 and net.sleeps >= 3
    assert net.sleep_replays == 30 * net.sleeps + (30 - net._sleep_debt if net.sleeping else 0)
    block = _cortex(replay=1.0, stored_labels=True, sleep_every=50, sleep_replays=30)
    for _ in range(120):
        c = int(rng.integers(4)); block.step(_blob(rng, c), c)
    assert block.sleeps == 2 and block.sleep_replays == 60 and not block.sleeping


def test_sleep_downscales_globally_preserving_relative_weights_and_prunes():
    rng = np.random.default_rng(14)
    net = _cortex(replay=1.0, stored_labels=True, sleep_replays=1, sleep_downscale=0.2, sleep_prune=0.05)
    for _ in range(150):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net.sleep_replays_n = 0                           # sólo la renormalización
    net.proj.learn = lambda *a, **k: None
    W0 = net.proj.W.copy()
    x = _blob(rng, 1)
    p0 = net.forward(x)
    net.sleep(0)
    W1 = net.proj.W
    keep = W1 != 0
    assert np.allclose(W1[keep], 0.8 * W0[keep], rtol=1e-6)    # multiplicativo: relaciones intactas
    assert net.pruned_synapses == int((~keep & (W0 != 0)).sum()) > 0
    assert np.all(np.abs(W0[~keep & (W0 != 0)]) * 0.8 < 0.05 * np.abs(0.8 * W0).max() + 1e-7)


def test_sleep_release_frees_consolidated_episodes_but_keeps_some_per_class():
    rng = np.random.default_rng(15)
    net = Cortex((8, 8, 1), 4, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                 heads=[dict(source="input", episodic=True, layer=dict(theta=0.995))],
                 projection=dict(source="all"), replay=1.0, joint=False, stored_labels=True,
                 sleep_replays=400, sleep_release=0.3, sleep_keep=3)
    for _ in range(300):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    n0 = mem.layer.n
    net.sleep()
    assert net.released > 0 and mem.layer.n == n0 - net.released
    lab = mem.labels(True)
    assert n0 > 4 * 3 and all((lab == c).sum() >= 3 for c in range(4))
    assert set(np.unique(lab)) == set(range(4))        # ninguna clase se queda sin recuerdos


def test_idle_advances_the_pending_sleep_without_touching_the_last_input():
    rng = np.random.default_rng(16)
    net = _cortex(replay=0.0, stored_labels=True, sleep_every=20, sleep_replays=10, sleep_micro=1)
    for _ in range(40):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net.forward(_blob(rng, 2))
    caches = [a._cache for a in net.areas]
    done = sum(net.idle(5) for _ in range(5))
    assert done > 0 and all(a._cache is c for a, c in zip(net.areas, caches))


# ---------------------------------------------------------------- F7: causas latentes
def _cause_stream(seed=0, streak=2):
    """Clase 0: 15 de las dimensiones 0-29 activas al azar (varias neuronas por clase)."""
    rng = np.random.default_rng(seed)

    def sample(lo, hi):
        x = np.zeros(60, dtype=np.float32)
        d = rng.choice(np.arange(lo, hi), 15, replace=False)
        x[d] = rng.uniform(0.5, 1.0, 15)
        return x
    net = BioElasticNet(60, 3, episodic=True, causes=True, cause_streak=streak, cause_n=10, cause_est=50,
                        layer=dict(theta=0.65), readout=dict(consolidation=5.0))
    far = np.zeros(60, dtype=np.float32); far[45:60] = 1.0   # la etiqueta 1 ya existe, lejos
    for _ in range(300):
        net.step(sample(0, 30), 0)
        if _ % 10 == 0:
            net.step(far, 1)
    return net, sample


def test_same_key_with_a_new_label_updates_the_old_memory():
    acc = {}
    for causes in (True, False):
        net, sample = _cause_stream()
        net.causes = causes
        for _ in range(150):                               # las mismas claves, ahora con etiqueta 1
            net.step(sample(0, 30), 1)
        acc[causes] = np.mean([net.predict(sample(0, 30)) == 1 for _ in range(200)])
        if causes:
            assert net._pairs[(0, 1)][4] is True           # la clave es la que el recuerdo esperaba
            assert net.relabeled > 0
    assert acc[True] > acc[False] + 0.2                    # se actualiza más rápido que sin inferencia


def test_neighbouring_keys_with_a_new_label_create_a_new_cause_and_protect_the_old():
    net, sample = _cause_stream()
    n0 = net.layer.n
    before = net.labels(True)[:n0].copy()
    for _ in range(150):                                   # claves vecinas (desplazadas) con etiqueta 1
        net.step(sample(4, 34), 1)
    assert net._pairs[(0, 1)][4] is False                  # la clave no es la esperada: causa nueva
    assert net.protected > 0 and net.relabeled == 0 and net.layer.n > n0
    assert np.array_equal(net.labels(True)[:n0], before)   # los recuerdos viejos conservan su etiqueta
    assert np.mean([net.predict(sample(0, 30)) == 0 for _ in range(200)]) > 0.9


def test_parallel_hypotheses_keep_the_old_memory_and_let_later_evidence_choose():
    net, sample = _cause_stream()
    net.cause_mode = "parallel"
    n0 = net.layer.n
    old = np.flatnonzero(net.labels(True)[:n0] == 0)
    W0 = net.readout.W[:, old].copy()
    for _ in range(150):                                   # las mismas claves, ahora con etiqueta 1
        net.step(sample(0, 30), 1)
    assert net.superseded > 0 and net.relabeled == 0
    assert np.array_equal(net.readout.W[:, old], W0[:, :]) or np.abs(net.readout.W[:, old] - W0).sum() < 2.0
    assert (net.ep["y"][old] == 0).all()                   # el recuerdo viejo sigue ahí, intacto
    assert np.mean([net.predict(sample(0, 30)) == 1 for _ in range(200)]) > 0.9   # pero ya no vota
    silenced = old[net.ep["v"][old] < 0.5]
    assert len(silenced) and (net.labels(True)[silenced] == -1).all()   # ni se repasa
    for _ in range(60):                                    # la etiqueta vieja vuelve: se recupera sola
        net.step(sample(0, 30), 0)
    assert (net.ep["v"][old] >= 0.5).mean() > 0.5
    assert np.mean([net.predict(sample(0, 30)) == 0 for _ in range(200)]) > 0.6


def test_a_brand_new_label_never_rewrites_an_old_memory():
    net, sample = _cause_stream()
    net.cause_est = 1000                                   # la etiqueta 2 aparece ahora: no está establecida
    n0 = net.layer.n
    for _ in range(150):                                   # las mismas claves con una etiqueta nunca vista
        net.step(sample(0, 30), 2)
    assert net.relabeled == 0 and net.protected > 0        # etiqueta recién aparecida: algo nuevo
    assert (net.labels(True)[:n0] != 2).all()


def test_a_memory_whose_label_keeps_being_confirmed_is_not_a_candidate():
    rel = {}
    for streak in (1, 6):
        net, sample = _cause_stream(streak=streak)
        rng = np.random.default_rng(3)
        for _ in range(300):                               # las dos etiquetas conviven en la misma zona
            net.step(sample(0, 30), int(rng.integers(2)))
        rel[streak] = net.relabeled
    assert rel[6] < 0.1 * rel[1]                           # sin rachas de conflictos no hay causa dormida


def test_without_causes_the_head_behaves_as_before():
    rng = np.random.default_rng(1)
    x = [np.clip(rng.random(60).astype(np.float32) * (rng.random(60) < 0.3), 0, 1) for _ in range(120)]
    y = rng.integers(3, size=120)
    nets = [BioElasticNet(60, 3, episodic=True, layer=dict(theta=0.5)) for _ in range(2)]
    nets[1].causes = False
    for xi, yi in zip(x, y):
        for n in nets:
            n.step(xi, int(yi))
    assert np.array_equal(nets[0].readout.W[:, :nets[0].layer.n], nets[1].readout.W[:, :nets[1].layer.n])
    assert nets[0].relabeled == 0 and nets[0].protected == 0


def test_protected_classes_are_not_depressed_in_the_slow_system():
    rng = np.random.default_rng(18)
    net = Cortex((8, 8, 1), 4, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                 heads=[dict(source="input", episodic=True, causes=True, cause_streak=1, cause_n=3)],
                 projection=dict(source="all"), replay=0.0, joint=False)
    for _ in range(200):
        c = int(rng.integers(3)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    for _ in range(200):
        x = np.clip(_blob(rng, 0) * 0.7 + _blob(rng, 3) * 0.7, 0, 1)
        net.forward(x)
        W0 = net.proj.W.copy()
        net.teach(3)
        prot = [c for c in mem.protect_classes.tolist() if c != 3]
        if prot:
            assert np.array_equal(net.proj.W[prot], W0[prot])   # la clase vieja no se deprime
            return
    raise AssertionError("ninguna causa nueva protegida")


def test_fallback_recall_never_drops_the_memory_vote():
    rng = np.random.default_rng(19)
    net = _cortex(recall="fallback", recall_margin=0.3, stored_labels=True)
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    for _ in range(30):
        net.forward(_blob(rng, int(rng.integers(4))))
        S = net.parts()["slow"]; F = S + net.heads[0]._last.V
        if not net._recalled:
            assert np.array_equal(net._V, F)
        else:
            assert np.allclose(net._V, F + net._fast)


def test_frozen_schema_does_not_follow_the_learning_slow_system():
    rng = np.random.default_rng(20)
    net = _cortex(schema="measure", schema_frozen=10 ** 6, schema_known=5)
    for _ in range(100):
        c = int(rng.integers(3)); net.step(_blob(rng, c), c)
    Wf = net._Wf.copy()
    for _ in range(50):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    assert np.array_equal(net._Wf, Wf) and not np.array_equal(net.proj.W[:, :net.proj.n], Wf)


def test_weak_sleep_replays_the_least_consolidated_and_redundant_release_keeps_unique_memories():
    rng = np.random.default_rng(21)
    net = Cortex((8, 8, 1), 4, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                 heads=[dict(source="input", episodic=True, layer=dict(theta=0.995))],
                 projection=dict(source="all"), replay=1.0, joint=False, stored_labels=True,
                 sleep_replays=200, sleep_focus="weak", sleep_release=0.3, sleep_keep=1,
                 sleep_release_check="redundant")
    for _ in range(300):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    net.sleep()
    n = mem.layer.n
    assert (mem.ep["m_t"][:n] >= net._sleep_start).mean() > 0.5        # repasó casi todo
    assert 0 <= net.released <= 64
    lab = mem.labels(True)
    for j in range(n):                                   # lo que quedó sigue cubierto
        assert lab[j] >= 0
    assert set(np.unique(lab)) == set(range(4))


# ---------------------------------------------------------------- F9: codificación balanceada
def _stream(net, rng, phases, D=40):
    for c, steps in phases:
        for _ in range(steps):
            x = np.zeros(D, dtype=np.float32)
            x[c * 8:c * 8 + 8] = rng.uniform(0.5, 1.0, 8)
            x[rng.choice(D, 4, replace=False)] += rng.uniform(0.0, 0.3, 4).astype(np.float32)
            net.step(np.clip(x, 0, 1), c)


def test_balanced_encoding_keeps_an_even_share_for_a_class_learned_alone():
    """Con una sola clase presente no hay error: con "error" la primera queda con pocos
    episodios; con "balanced" (reservorio balanceado por clase) queda con su parte."""
    counts = {}
    for enc in ("error", "balanced"):
        net = BioElasticNet(40, 4, episodic=True, encoding=enc, layer=dict(max_neurons=60, fan_in=8))
        _stream(net, np.random.default_rng(0), [(0, 200), (1, 200), (2, 200)])
        y = net.ep["y"][:net.layer.n]
        counts[enc] = np.bincount(y[y >= 0], minlength=4)[:3]
    assert counts["balanced"].sum() == 60 and counts["balanced"].min() >= 19
    assert counts["error"][0] < counts["balanced"][0]


def test_balanced_encoding_is_inert_without_a_neuron_cap_and_survives_state():
    rng = np.random.default_rng(1)
    a = BioElasticNet(40, 4, episodic=True, layer=dict(fan_in=8))
    b = BioElasticNet(40, 4, episodic=True, encoding="balanced", layer=dict(fan_in=8))
    _stream(a, np.random.default_rng(1), [(0, 80), (1, 80)])
    _stream(b, np.random.default_rng(1), [(0, 80), (1, 80)])
    assert a.layer.n == b.layer.n and np.array_equal(a.layer.pre[:a.layer.n], b.layer.pre[:b.layer.n])
    c = BioElasticNet(40, 4, episodic=True, encoding="balanced", layer=dict(max_neurons=30, fan_in=8))
    _stream(c, rng, [(0, 100), (1, 100)])
    back = BioElasticNet.from_state(c.state())
    assert np.array_equal(back._seen_n, c._seen_n) and np.array_equal(back._full, c._full)


# ---------------------------------------------------------------- F10: reconsolidación por causa común
def _labeled_stream(net, rng, phases, D=48):
    """phases: [(pasos, {clase de la entrada: etiqueta})]; la clase c ocupa el bloque [6c, 6c+8)."""
    for steps, names in phases:
        cls = sorted(names)
        for _ in range(steps):
            c = int(rng.choice(cls))
            x = np.zeros(D, dtype=np.float32)
            x[c * 6:c * 6 + 8] = rng.uniform(0.5, 1.0, 8)
            x[rng.choice(D, 4, replace=False)] += rng.uniform(0.0, 0.3, 4).astype(np.float32)
            net.step(np.clip(x, 0, 1), names[c])


def test_reassign_relabels_a_renamed_class_and_keeps_a_new_similar_one():
    """Renombre (la clase 0 pasa a llamarse 5): los episodios viejos de 0 se vuelven a
    guardar como 5. Una clase nueva parecida (bloque superpuesto) no reescribe a la vieja."""
    base = {0: 0, 1: 1, 2: 2}
    out = {}
    for re in (True, False):
        net = BioElasticNet(48, 8, episodic=True, reassign=re, layer=dict(max_neurons=900, fan_in=8))
        _labeled_stream(net, np.random.default_rng(0), [(900, base), (1200, {0: 5, 1: 1, 2: 2})])
        y = net.ep["y"][:net.layer.n]
        out[re] = (int(np.sum(y == 0)), int(np.sum(y == 5)), net.reassigned)
    assert out[False][0] >= 100 and out[False][2] == 0, out
    assert out[True][2] >= 150 and out[True][0] < 20 and out[True][1] > out[False][1]
    net = BioElasticNet(48, 8, episodic=True, layer=dict(max_neurons=900, fan_in=8))
    _labeled_stream(net, np.random.default_rng(1), [(900, base), (1200, {3: 3}), (600, {1: 1, 2: 2, 3: 3})])
    y = net.ep["y"][:net.layer.n]
    assert net.reassigned == 0 and min(np.sum(y == c) for c in (0, 1, 2)) >= 150


def test_reassign_is_bit_identical_without_a_verdict_and_survives_state():
    a = BioElasticNet(48, 8, episodic=True, reassign=True, layer=dict(max_neurons=300, fan_in=8))
    b = BioElasticNet(48, 8, episodic=True, reassign=False, layer=dict(max_neurons=300, fan_in=8))
    for net in (a, b):
        _labeled_stream(net, np.random.default_rng(2), [(700, {0: 0, 1: 1}), (700, {2: 2, 3: 3})])
    assert a.reassigned == 0 and a._rstat
    assert a.layer.n == b.layer.n and np.array_equal(a.ep["y"][:a.layer.n], b.ep["y"][:b.layer.n])
    assert np.array_equal(a.readout.W[:, :a.layer.n], b.readout.W[:, :b.layer.n])
    back = BioElasticNet.from_state(a.state())
    assert back._rstat.keys() == a._rstat.keys() and back.reassigned == a.reassigned


def test_selective_scaling_spares_large_synapses_and_brings_overfiring_neuron_back():
    """Escalado selectivo en lazo cerrado: la salida que dispara de más (potenciada a mano,
    como lo reciente) baja hacia su parte 1/K sobre la sonda; sus sinapsis grandes quedan
    intactas, sólo bajan las chicas, y una salida que dispara de menos no se toca."""
    rng = np.random.default_rng(21)
    net = _cortex(stored_labels=True, sleep_replays=1, sleep_scale=0.5, sleep_spare=0.8, sleep_probe=200)
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net.sleep_replays_n = 0
    net.proj.learn = lambda *a, **k: None
    W = net.proj.W[:, :net.proj.n]
    W[3] += np.float32(0.9) * W[2]                         # la 3 invade lo de la 2 (como lo reciente)
    items = net._sleep_probe(200)
    def rate():                                             # probabilidad media de la salida 3
        P = []
        for i, h, _ in items:
            V = net.proj.potentials(i, h)[:4].astype(np.float64) / net.temperature
            e = np.exp(V - V.max()); P.append(e[3] / e.sum())
        return float(np.mean(P))
    r0 = rate()
    W0 = W.copy()
    net.sleep(0)
    W1 = net.proj.W[:, :net.proj.n]
    a = np.abs(W0[3]); big = a >= np.quantile(a[a > 0], 0.8)
    assert np.array_equal(W1[3][big], W0[3][big])           # lo grande se respeta
    assert np.all(np.abs(W1[3][~big]) <= np.abs(W0[3][~big]) + 1e-7)
    assert net.scale_lambda and net.scale_lambda[-1] > 0.0
    assert r0 > 0.25 and rate() < r0                        # disparaba de más y ahora menos
    changed = [o for o in range(4) if not np.array_equal(W1[o], W0[o])]
    assert 3 in changed and len(changed) < 4                # no es una renormalización uniforme


def test_priority_sleep_evocation_and_release_need_two_successes_in_different_sleeps():
    """Pieza D: el sueño priorizado repasa; al despertar se evoca con el lento solo y un
    episodio sale del almacén sólo tras dos evocaciones exitosas en sueños distintos."""
    rng = np.random.default_rng(22)
    net = _cortex(stored_labels=True, sleep_replays=1, sleep_focus="priority", sleep_evoke=0.5,
                  sleep_release=0.1, sleep_release_check="evoked", sleep_keep=1)
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    assert (mem.ep["s"][:mem.layer.n] >= 0).all()              # toda escritura tiene su saliencia
    n0 = mem.layer.n; r0 = net.replays
    net.sleep(40)
    assert net.sleep_replays == 20 and net.released == 0       # la mitad se reserva para evocar
    for _ in range(60):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    assert net.evocations == 20 and (mem.ep["ev"][:mem.layer.n] <= 1).all()
    assert net.replays - r0 == 40 + 60                          # mismo presupuesto: sueño + evocación + vigilia
    net.sleep(40)
    for _ in range(60):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net.sleep(40)                                              # libera lo evocado dos veces
    if net.released:
        assert mem.layer.n < n0 + 120


def test_rem_dreams_alternate_with_nrem_and_unlearn_only_spurious_attractors():
    """Pieza E: el plan del sueño alterna NREM decreciente y REM creciente; un sueño desde
    ruido que cae en una mezcla desaprende un poco la lectura del almacén; el lento no cambia."""
    rng = np.random.default_rng(23)
    net = _cortex(stored_labels=True, sleep_replays=1, sleep_rem=1.0, sleep_cycles=3, sleep_dream_match=0.999)
    for _ in range(150):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    net._start_sleep(60)
    plan = [list(x) for x in net._plan]
    nrem = [k for ph, k in plan if ph == "N"]; rem = [k for ph, k in plan if ph == "R"]
    assert nrem == sorted(nrem, reverse=True) and rem == sorted(rem) and sum(nrem) == 60 and sum(rem) == 60
    net.sleeping = False
    R = net.heads[0].readout
    W0 = R.W[:, :R.n].copy(); P0 = net.proj.W.copy()
    net.sleep_replays_n = 0
    net._dream_mean = net.heads[0].episodes[:net.heads[0].layer.n].mean(axis=0) / 255.0
    for _ in range(20):
        net._dream()
    assert net.dreams == 20 and net.spurious > 0
    assert np.array_equal(net.proj.W, P0)                       # la corteza no aprende en REM
    d = R.W[:, :R.n] - W0
    assert (d <= 1e-7).all() and (d < 0).any()                  # sólo anti-Hebb, y chico
    assert np.abs(d).max() <= net.spurious * 0.01 * R.lr + 1e-6   # a lo sumo eps x tasa por sueño espurio
