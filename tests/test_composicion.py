"""Modo serial del Thinker (escalón E, razonamiento composicional): un ancla sobre la oración leída
que persiste entre respuestas, miradas a palabras cercanas, el orden visto por el control,
significados por palabra en lo de largo plazo, FIN, la cuenta de respuestas en la posición
(contador) y el crédito transituacional con exclusividad mutua."""
import numpy as np

from bioelastic.thinker import _GLANCE, BACK, FOLLOW, JUDGE, RETURN, SAY, Thinker, _ptr, _Ptr

SER = dict(glance=(-3, 0), ctl=(-4, 4), dwell=24, prior=3.0, xsit=0.3, gist=False, realign=True,
           imitate=1.0, traj=False, reuse=0.0, far=0.0)          # la versión paso a paso (89da0ae)


def _serial(n=10, **kw):
    base = dict(memory=True, judge=True, copy=False, back=True, prev_io=False, cogmap=False,
                serial=dict(SER))
    return Thinker(n, **dict(base, **kw))


def _read(net, words):
    for w in words:
        net.observe(w)
    net.observe(None)


# ---------------------------------------------------------------------------------------- ancla
def test_pointer_walks_the_sentence_in_order_even_with_repeated_words():
    net = _serial()
    _read(net, [1, 2, 1, 3])
    f = net._serial_focus()
    assert isinstance(f, _Ptr) and tuple(f) == (1,) and (f.p, f.d, f.ret) == (0, 0, 0)
    # la cadena de la memoria episódica es ambigua con palabras repetidas: tras «1» vinieron 2 y 3
    assert set(net._recall((1,))[0].tolist()) == {2, 3}
    # el ancla no: recorre la oración en orden, posición por posición, hasta pasar el final
    seen = []
    while FOLLOW in net._allowed(0, f):
        (f,) = net._successors(FOLLOW, f, None, None)
        seen.append((f.p, tuple(f)))
    assert seen == [(1, (2,)), (2, (1,)), (3, (3,)), (4, ())]
    end = net._allowed(0, f)
    assert SAY not in end and JUDGE in end                         # pasado el final: no hay palabra que decir
    (b,) = net._successors(BACK, f, None, None)
    assert (b.p, tuple(b)) == (3, (3,))
    (r,) = net._successors(RETURN, b, None, None)
    assert (r.p, r.d, r.ret, tuple(r)) == (0, 0, 1, (1,))          # volver deja la marca de que volvió
    start = net._allowed(0, _ptr(f.s, 0))
    assert BACK not in start and RETURN not in start and FOLLOW in start
    assert not any(a >= _GLANCE for a in start)                    # no hay palabras antes del principio
    assert set(net._allowed(0, _ptr(f.s, 3))) >= {_GLANCE, _GLANCE + 1, _GLANCE + 2}


def test_pointer_persists_between_answers_and_restarts_with_a_new_sentence():
    net = _serial()
    _read(net, [1, 2, 3])
    net.answer(None)
    p0 = net._ptr
    net.answer(None)
    p1 = net._ptr
    assert p1.s is p0.s                                            # la misma oración
    if not any(a in (FOLLOW, BACK, RETURN) for a in net._path):    # respondió sin mover el ancla:
        assert (p1.p, p1.d) == (p0.p, p0.d + 1)                    # una respuesta más en esa posición
    _read(net, [4, 5])
    f = net._serial_focus()
    assert tuple(f.s) == ((4,), (5,)) and (f.p, f.d) == (0, 0)


def test_the_control_sees_the_order_and_the_knowledge_sees_single_words():
    """El multiconjunto ya no confunde: «1 2» y «2 1» dan estados distintos al control (cada
    palabra con su distancia al ancla), mientras que lo de largo plazo recibe la palabra sola y
    su significado vale en cualquier oración."""
    net = _serial()
    a, b = _ptr(((1,), (2,)), 0), _ptr(((2,), (1,)), 1)            # el ancla en «1» en las dos
    sa = set(net._state(0, -1, 0, a, net._recall(a), frozenset())[0].tolist())
    sb = set(net._state(0, -1, 0, b, net._recall(b), frozenset())[0].tolist())
    assert sa != sb
    assert net._glance_content(a, 0)[0].tolist() == net._glance_content(b, 0)[0].tolist() == [1]
    assert net._glance_content(b, -1)[0].tolist() == [2]           # mirar una palabra atrás: «2»


def test_serial_off_keeps_the_previous_layout():
    """Sin la opción, la disposición del contenido, del estado y de las acciones es la de antes
    (números de v0.3-dev 8c85da2, con los valores por defecto de entonces, back apagado, y con las
    opciones de R3)."""
    for kw, (dc, ds, na) in ((dict(memory=True, judge=True, back=False, prev_io=False, cogmap=False), (10, 22, 8)),
                            (dict(memory=True, judge=True, back=True, prev_io=False, cogmap=False), (10, 29, 9)),
                            (dict(memory=True, judge=True, prev_io=True, back=True, cogmap=True),
                             (10, 198, 9)),
                            (dict(n_cues=2, memory=True, registers=2, back=False, prev_io=False, cogmap=False), (14, 81, 8))):
        t = Thinker(10, serial=False, **kw)
        assert (t.D_content, t.D_state, t._n_act) == (dc, ds, na), kw
        assert RETURN not in t.actions


def test_the_serial_judgment_sees_only_the_cue():
    """El juicio del modo serial dice «terminé»; si viera la posición, aprendía a adivinar el
    primer símbolo de la salida por la posición (como el diseño anterior con la posición ordinal)."""
    net = _serial()
    _read(net, [1, 2])
    f = net._serial_focus()
    s = net._state(0, -1, 0, f, net._recall(f), frozenset())
    assert net._base(s)[0].tolist() == [0, net.o_cue]


# ---------------------------------------------------------------------------------------- FIN y significado por palabra
_LEX = dict(memory=True, judge=True, copy=False, back=False, prev_io=False, cogmap=False,
            max_steps=6, serial=dict(SER))


def _translate(net, seq, f, fin, learn, max_len=12):
    """Una oración y su salida `f(seq)` + FIN, un símbolo por respuesta (sin exploración: los
    errores los explica la búsqueda retrospectiva)."""
    _read(net, seq)
    gold = list(f(seq)) + [fin]
    outs = []
    for t in range(len(gold) if learn else max_len):
        o = net.answer(None)
        if learn:
            net.feedback(target=gold[t])
        outs.append(o)
        if not learn and o == fin:
            break
    return outs == gold


def _trained(f, W=6, n_train=300, seed=0, lens=(1, 4), **kw):
    rng = np.random.default_rng(seed)
    net = Thinker(2 * W + 1, seed=seed, **dict(_LEX, **kw))
    for _ in range(n_train):
        net.reset()
        _translate(net, list(rng.integers(0, W, int(rng.integers(lens[0], lens[1] + 1)))), f, 2 * W, True)
    net.plastic = False
    return net, rng


def _accuracy(net, rng, f, W=6, lengths=(5, 6), n=25):
    ok = []
    for L in lengths:
        for _ in range(n):
            net.reset()
            ok.append(_translate(net, list(rng.integers(0, W, L)), f, 2 * W, False))
    return float(np.mean(ok))


def _lexicon(net, W=6):
    """Cuántas palabras tienen establecido su significado correcto (w -> w + W)."""
    return sum(net._know(net._content((w,))) == (w + W, True) for w in range(W))


def test_fin_and_word_meanings_generalize_to_new_and_longer_sentences():
    """«a b c» -> «A B C FIN». Entrenado con 1 a 4 palabras, congelado: oraciones nuevas de 5 y 6
    palabras salen exactas, con FIN justo al final. Lo de largo plazo guarda un significado por
    palabra (pocas neuronas), no oraciones."""
    W = 6
    iconic = lambda seq: [w + W for w in seq]                      # noqa: E731
    net, rng = _trained(iconic, W)
    assert _accuracy(net, rng, iconic, W) >= 0.9
    assert _lexicon(net, W) == W and net.say.layer.n <= 3 * W


def test_the_output_order_is_learned_by_the_control_not_by_the_knowledge():
    """«a b c» -> «C B A FIN»: la salida no sigue el orden de la entrada (no es icónica). El
    crédito transituacional le enseña a lo de largo plazo el significado de la palabra que causó
    cada símbolo aunque el control haya mirado otra: queda una neurona por palabra. Sin ese
    crédito (se corrige la palabra mirada, como antes) también termina sabiendo los significados,
    pero con prototipos de más (las correcciones sobre palabras mal miradas). Medido, semillas 0-2,
    200 oraciones: con el crédito, 6 neuronas y el léxico completo en las tres; sin él, 9-13
    neuronas. (El crédito no hace más rápido este caso: exacta 0.98/0.98/0.70 contra
    0.52/0.82/0.80 con 200 oraciones, 1.00/0.86/0.50 contra 0.88/1.00/1.00 con 400.)"""
    W = 6
    rev = lambda seq: [w + W for w in seq[::-1]]                   # noqa: E731
    net, rng = _trained(rev, W, n_train=400, lens=(2, 3))
    assert _lexicon(net, W) == W and net.say.layer.n == W
    assert _accuracy(net, rng, rev, W, lengths=(2, 3)) >= 0.8
    on = [_trained(rev, W, n_train=200, lens=(2, 3), seed=sd)[0] for sd in (0, 1, 2)]
    off = [_trained(rev, W, n_train=200, lens=(2, 3), seed=sd, serial=dict(SER, xsit=0.0))[0] for sd in (0, 1, 2)]
    assert all(_lexicon(t, W) == W and t.say.layer.n == W for t in on)
    assert min(t.say.layer.n for t in off) > W


def test_the_count_of_answers_in_a_position_repeats_and_stops():
    """Contador: «x twice» -> «X X», «x thrice» -> «X X X», «x» -> «X», y oraciones de dos frases
    con «and». La cuenta de respuestas del ancla en la posición decide cuántas veces repetir y
    cuándo seguir; se generaliza a combinaciones nuevas de frases conocidas."""
    U, TW, TH, AND = range(4), 4, 5, 6
    N = 13; FIN = 12
    meaning = {u: 7 + u for u in U}

    def out(seq):
        res, i = [], 0
        while i < len(seq):
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            k = 2 if nxt == TW else 3 if nxt == TH else 1
            res += [meaning[seq[i]]] * k
            i += (2 if k > 1 else 1) + 1                           # la frase y el «and» que sigue
        return res
    phrases = [(u,) for u in U] + [(u, TW) for u in U] + [(u, TH) for u in U]
    cmds = phrases + [p + (AND,) + q for p in phrases for q in phrases]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(cmds))
    train = [cmds[i] for i in order[:len(cmds) // 2]]
    test = [cmds[i] for i in order[len(cmds) // 2:]]
    net = Thinker(N, seed=0, **dict(_LEX, max_steps=8))
    for _ in range(4):
        for i in rng.permutation(len(train)):
            net.reset()
            _translate(net, list(train[i]), out, FIN, True)
    net.plastic = False
    ok = []
    for c in test:
        net.reset()
        ok.append(_translate(net, list(c), out, FIN, False))
    assert np.mean(ok) >= 0.8, np.mean(ok)


def test_mutual_exclusivity_gives_the_new_symbol_to_the_new_word():
    """Dos palabras que siempre aparecen juntas explican igual de bien un símbolo nuevo; si una ya
    significa otra cosa (establecido), la causa es la otra (exclusividad mutua)."""
    net = _serial(n=8)
    for _ in range(4):                                             # «1 2» -> 5 (siempre juntas)
        net._xs_count(((1,), (2,)), {5})
    for _ in range(4):                                             # otros episodios sin ellas
        net._xs_count(((3,),), {6})
    net._instr = ((1,), (2,))
    assert net._xs_cause(5) in (1, 2)
    for _ in range(3):                                             # «1» ya significa 7, establecido
        net.say.forward(net._content((1,)))
        net.say.teach(7)
    assert net._know(net._content((1,))) == (7, True)
    assert net._xs_cause(5) == 2
    assert net._xs_cause(6) is None                                # ninguna de las dos explica el 6


# ---------------------------------------------------------------------------------------- trayectoria entera (`traj`)
def _lexicon_given(net, meanings, fin):
    """Léxico establecido de entrada (palabra -> símbolo) y el juicio «terminé» (FIN) establecido."""
    from bioelastic.thinker import _key
    for w, m in meanings.items():
        for _ in range(3):
            net.teach_content((w,), m)
    f = _ptr(((0,),), 0)
    js = net._base(net._state(0, -1, 0, f, net._recall(f), frozenset()))
    for _ in range(3):
        net.judge.forward(js)
        net.judge.teach(fin)
    o = int(net.judge.peek(js))
    net.M.observe(("judge", _key(js)), o)
    net.M.outcome(("judge", _key(js)), o, True)
    assert all(net._know(net._content((w,))) == (m, True) for w, m in meanings.items())
    assert net.M.predict(("judge", _key(js))) == (fin, True)


def test_traj_aligns_the_whole_episode_one_to_one_and_reactive():
    """«1 2 1» -> «5 6 5 FIN» con el léxico dado: la mejor alineación del episodio dice cada
    posición una sola vez (el segundo 5 sale del segundo «1», no de repetir el primero: sesgo uno a
    uno) y es reactiva en todo el episodio (en un mismo estado, la misma acción)."""
    net = _serial(n=10, serial=dict(SER, traj=True, beam=4, reuse=1.0, far=0.5))
    _lexicon_given(net, {1: 5, 2: 6}, 9)
    _read(net, [1, 2, 1])
    for g in (5, 6, 5, 9):
        net.answer(None)
        net.feedback(target=g)
    assert net._beam is not None and net._traj_n == [4, 0]           # explicó los 4 objetivos
    cost, f, steps, seen = net._beam[0]
    assert f.said == (1, 1, 1)                                       # cada posición, una vez
    acts = {}
    for st, _, a in steps:
        assert acts.setdefault(st[0].tobytes(), int(a)) == int(a)    # reactiva en todo el episodio
    W = net.Wc.copy()
    net.reset()                                                      # al cerrar: imita la trayectoria
    assert not np.array_equal(W, net.Wc)
    assert net.traj_stats[("episodios", "3-4")] == 1 and net.traj_stats[("veces que se vació", "3-4")] == 0


def test_traj_prefers_moving_the_anchor_to_the_word_it_says():
    """«1 2» -> «6 5 FIN» con el control sin aprender: desde «2», decir «1» mirando hacia atrás es
    lo más barato; con `far` (el ancla sobre la palabra que se dice) cuesta más que llevar el ancla
    a «1» y decirla ahí."""
    def run(far):
        net = _serial(n=10, serial=dict(SER, traj=True, beam=4, reuse=1.0, far=far, prior=0.0))
        _lexicon_given(net, {1: 5, 2: 6}, 9)
        _read(net, [1, 2])
        for g in (6, 5, 9):
            net.answer(None)
            net.feedback(target=g)
        return [int(a) for _, _, a in net._beam[0][2]]
    assert any(a >= _GLANCE for a in run(0.0))
    moved = run(5.0)
    assert not any(a >= _GLANCE for a in moved) and (BACK in moved or RETURN in moved)


def test_traj_off_changes_nothing():
    """Sin `traj` la alineación no existe (los otros tests del modo serial cubren lo de antes)."""
    net = _serial()
    assert net._traj is False and net._beam is None
    _read(net, [1, 2])
    net.answer(None); net.feedback(target=5)
    assert net._beam is None and net.traj_stats == {}


def test_one_network_by_default_serial_with_traj_and_the_rest_unchanged():
    """Por defecto el modo serial con la imitación de la trayectoria está encendido y se activa por
    episodio (oración leída y `answer(None)`): una misma red aprende a traducir en orden invertido
    y, en las respuestas con pregunta, se comporta como sin la opción (mismas respuestas, mismas
    decisiones y los mismos pesos fuera del bloque serial)."""
    W = 6
    rev = lambda seq: [w + W for w in seq[::-1]]                   # noqa: E731
    net = Thinker(2 * W + 1, seed=0, memory=True, judge=True, copy=False, back=True, max_steps=6, budget=128)
    assert net.serial and net._traj
    rng = np.random.default_rng(0)
    for _ in range(200):
        net.reset()
        _translate(net, list(rng.integers(0, W, int(rng.integers(2, 4)))), rev, 2 * W, True)
    net.plastic = False
    assert _accuracy(net, rng, rev, W, lengths=(2, 3)) >= 0.9

    def run(**kw):
        r = np.random.default_rng(16)
        t = Thinker(16, memory=True, seed=0, **kw)
        outs = []
        for _ in range(60):
            keys = r.permutation(8)[:5]; vals = 8 + r.integers(8, size=4)
            t.reset()
            for k, v in zip(keys[:4], vals):
                t.observe(int(k)); t.observe(int(v)); t.observe(None)
            q = int(keys[r.integers(4)])
            outs.append(t.answer(q, explore=True)); t.feedback(target=int(vals[list(keys[:4]).index(q)]))
        return t, outs
    off, o_off = run(serial=False)
    on, o_on = run()
    assert o_on == o_off and on.blame.tolist() == off.blame.tolist()
    assert on.decisions[:len(off.decisions)].tolist() == off.decisions.tolist()
    nz = lambda x: np.sort(x[x != 0])                              # noqa: E731
    mask = np.ones(on.Wc.shape[1], bool); mask[on.o_ser:on._o_ser_end] = False
    assert np.array_equal(nz(off.Wc), nz(on.Wc[:, mask]))


def test_serial_traj_episodes_teach_the_control_only_through_the_alignment():
    """En un episodio serial con `traj`, el actor no aprende por TD (la traza repartía el castigo
    de una acción explorada, como COPIAR sobre el ancla, entre las decisiones correctas de las
    respuestas anteriores); el crítico sí. Fuera de lo serial, el actor por TD sigue igual."""
    net = Thinker(10, memory=True, judge=True)
    rng = np.random.default_rng(0)
    for ser in (True, False):
        net._ser_ep = ser
        net.Ec = rng.random(net.Wc.shape); net.ev = rng.random(net.wv.shape)
        W, v = net.Wc.copy(), net.wv.copy()
        net._update(1.0)
        assert np.array_equal(W, net.Wc) == ser and not np.array_equal(v, net.wv)


# ---------------------------------------------------------------- demostraciones del episodio (MLC)
def test_demonstrations_give_word_meanings_and_a_rule_in_context_with_frozen_weights():
    """Con los pesos lentos congelados y sin entrenamiento previo: «dax -> RED», «wif -> BLUE» y
    «dax fep -> RED RED RED» como demostraciones; «wif fep» sale «BLUE BLUE BLUE» (el significado de
    «wif» se recuerda de la demostración y la regla de «fep» se imita en los pesos rápidos, sobre la
    clase de la palabra y no su identidad). Los pesos rápidos se borran al cerrar el episodio."""
    DAX, WIF, FEP, RED, BLUE = 0, 1, 2, 5, 6
    net = Thinker(10, seed=0, memory=True, judge=True, back=True, max_steps=10, budget=128)
    net.plastic = False
    net.reset()
    net.demo([DAX], [RED]); net.demo([WIF], [BLUE]); net.demo([DAX, FEP], [RED, RED, RED])
    assert net._ep_meaning(WIF) == BLUE and net._ep_meaning(FEP) == -1
    _read(net, [WIF, FEP])
    outs = [net.answer(None) for _ in range(3)]
    assert outs == [BLUE] * 3
    assert all(net._is_recall(a) for a in [net._path[-1]])
    assert net._Wf is not None and np.any(net._Wf)
    W = net.Wc.copy()
    net.reset()
    assert net._Wf is None and not net._demos and np.array_equal(W, net.Wc)


def test_without_demonstrations_recall_is_not_available():
    net = _serial()
    _read(net, [1, 2])
    f = net._serial_focus()
    assert not any(net._is_recall(int(a)) for a in net._allowed(0, f))


def test_in_serial_episodes_the_orchestra_changes_nothing_without_prev_io_and_cogmap():
    """Guardia del modo serial ante la orquesta: en lo serial JUZGAR y RETROCEDER están siempre, y
    con ellos sus señales (franjas abiertas en los episodios seriales); fuera de lo serial siguen
    cerradas al nacer. Sin prev_io ni cogmap, una corrida serial con traj (mini-SCAN, léxico
    aprendido en línea) da exactamente lo mismo con la orquesta que sin ella."""
    net = Thinker(10, seed=0, memory=True, judge=True, back=True)
    for m in ("judge", "back"):
        lo, hi = net._ranges[m][0]
        for ser, n in ((False, 0), (True, hi - lo)):
            net._ser_ep = ser
            assert net._on(m, 0) == ser
            assert len(net._finish_state(list(range(lo, hi)), 0)[0]) == n
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    import exp_composicion as C
    cmds = C.mini_commands()
    words = list(C.MINI_U) + ["left", "twice", "and", "after"]
    V = {w: i for i, w in enumerate(words + ["A", "B", "C", "D", "L", "<fin>"])}
    items = [cmds[i] for i in np.random.default_rng(0).permutation(len(cmds))[:40]]
    res = {}
    for orq in (True, False):
        net = Thinker(len(V), seed=0, memory=True, judge=True, back=True, prev_io=False, cogmap=False,
                      max_steps=10, budget=128, orchestra=orq)
        outs = [C.serial_item(net, c, o, V, True, max_len=12)[1] for c, o in items + items]
        res[orq] = (outs, net.Wc.copy())
    assert res[True][0] == res[False][0] and np.array_equal(res[True][1], res[False][1])


def test_previous_answer_is_known_without_a_verdict():
    """prev_io: la respuesta previa es una copia eferente. Sin maestro (producción libre), la segunda
    respuesta del episodio ve que hubo una primera, con el veredicto propio (¿salió de conocimiento
    establecido?); con maestro, el veredicto es el de afuera. Antes, sin `feedback`, cada paso decía
    «sin respuesta previa», una señal que en el entrenamiento sólo tenía la primera respuesta (P1 con
    la franja abierta: 0.048 / 0.114 / 0.054; con el veredicto propio, 0.443 / 0.647 / 0.455)."""
    net = _serial(prev_io=True)
    for _ in range(3):
        net.teach_content((1,), 7)
    net.plastic = False
    net.reset(); _read(net, [1, 2])
    o = net.answer(None)
    sure = net.answer_confidence()[1]
    assert net._q[0].prev is None                                  # primera respuesta: no hay previa
    net.answer(None)
    assert net._q[0].prev == (o, sure)                             # la segunda la ve, sin maestro
    net.plastic = True
    net.reset(); _read(net, [1, 2])
    o = net.answer(None)
    net.feedback(target=o + 1)                                     # el maestro dice que no
    assert net._prev == (o, False)
