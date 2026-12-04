"""Ronda 3 de razonamiento: mapa y back sin daño. (Conjuntos de tareas y neuromodulación se borraron
en la orquesta: ver `Thinker`.)"""
import numpy as np

from bioelastic.thinker import Thinker


# ---------------------------------------------------------------- F2: estructura del mapa
def _events(pairs):
    return [(frozenset([a]), (b,), t) for t, (a, b) in enumerate(pairs)]


def test_map_code_tells_partial_from_complete_maps():
    from bioelastic.cogmap import COMPLETE, NONE, PARTIAL, map_code
    assert map_code([]) == NONE
    assert map_code([(frozenset([1, 2]), (3,), 0)]) == NONE          # sólo relaciones de a un símbolo
    assert map_code(_events([(1, 2), (3, 4)])) == PARTIAL              # dos fragmentos
    assert map_code(_events([(1, 2), (2, 3), (3, 4)])) == COMPLETE     # una cadena
    assert map_code(_events([(1, 2), (2, 3), (3, 1)])) == COMPLETE     # un ciclo
    assert map_code(_events([(1, 2), (1, 3)])) == PARTIAL              # una rama
    assert map_code(_events([(1, 2), (2, 3), (1, 2)])) == COMPLETE     # repetir una relación no ramifica


def test_expected_size_makes_a_short_chain_partial():
    from bioelastic.cogmap import COMPLETE, PARTIAL, SizePrior, map_code
    sp = SizePrior()
    sp.learn(_events([(1, 2), (2, 3), (3, 4), (4, 5)]))
    assert sp.expected() == 5
    sp.learn(_events([(1, 2), (3, 4)]))                                 # un mapa a medio armar no enseña
    assert sp.expected() == 5
    short = _events([(1, 2), (2, 3), (3, 4)])
    assert map_code(short, sp.expected()) == PARTIAL
    assert map_code(_events([(i, i + 1) for i in range(7)]), sp.expected()) == COMPLETE   # más largo: completo


def test_cogmap_state_layout_and_size_learning_only_with_plasticity():
    a = Thinker(20, memory=True, judge=True, speak=True, back=True, cogmap=False, seed=0)
    b = Thinker(20, memory=True, judge=True, speak=True, back=True, cogmap=True, seed=0)
    c = Thinker(20, memory=True, judge=True, speak=True, back=True, cogmap="sin_posicion", seed=0)
    assert b.D_state == a.D_state + 3 + 36 + 12 * (b._n_act + 1) and c.D_state == a.D_state + 3
    for x in (1, 2, 3, 4):
        b.observe(x); b.observe(x + 1); b.observe(None)
    b.answer(5)
    assert b._mapc == 2
    b.plastic = False; b.reset()
    assert b._map_size.expected() == 0                                  # congelado no aprende el tamaño
    b.plastic = True
    for x in (1, 2, 3, 4):
        b.observe(x); b.observe(x + 1); b.observe(None)
    b.reset()
    assert b._map_size.expected() == 5


def test_judge_candidate_learns_a_target_tied_to_a_structural_position():
    """Si respondió la memoria episódica y no había camino, el juicio aprende el objetivo
    para ese estado con marca y captura: FIN (siempre el mismo al final de la cadena) se
    consolida y el modelo interno lo da por fiable; un objetivo que cambia cada vez, no."""
    from bioelastic.thinker import COPY, _key
    net = Thinker(30, memory=True, judge=True, speak=True, back=True, cogmap=True, seed=0)
    net._open_gate("cogmap", 0, "prueba")                              # (la franja abierta: ver `_on`)
    FIN = 29

    def episode(target):
        net.reset()
        for x in (1, 2, 3):
            net.observe(x); net.observe(x + 1); net.observe(None)
        net.answer(4, explore=False)
        net._path[-1] = COPY                                            # respondió la memoria
        net.feedback(target=target)
        return ("judge", _key(net._base(net._fs)))
    k = episode(10); episode(11); episode(12)
    assert not net.M.predict(k)[1]
    episode(FIN); k = episode(FIN)
    out, sure = net.M.predict(k)
    assert out == FIN and sure


# ---------------------------------------------------------------- F3: back sin daño
def test_predecessors_are_seen_only_after_going_back():
    from bioelastic.thinker import BACK, _recall_back
    for back, always in ((True, False), ("automatico", True)):
        net = Thinker(20, memory=True, judge=True, speak=True, back=back, seed=0)
        net._open_gate("back", 0, "prueba")                            # (la franja abierta: ver `_on`)
        for a, b in ((1, 2), (2, 3)):
            net.observe(a); net.observe(b); net.observe(None)
        f = (2,); bk = _recall_back(net.fast.events, f)
        hold = frozenset((1,))
        s0 = net._state(0, -1, 0, f, net._recall(f), hold, back=bk)[0] % net.D_base
        s1 = net._state(0, BACK, 1, f, net._recall(f), hold, back=bk)[0] % net.D_base
        o, k = net.o_back, (5 if back is True else 3)
        seen0 = [i for i in s0 if o <= i < o + k]; seen1 = [i - o for i in s1 if o <= i < o + k]
        assert bool(seen0) == always
        assert 1 in seen1                                                  # un predecesor
        if back is True:
            assert 4 in seen1                                              # y es lo sostenido


def test_going_back_from_the_first_keeps_the_focus_and_marks_the_failure():
    """Retroceder desde algo sin predecesor no vacía el foco: queda, con la marca de que la
    consulta falló (distinta de «retrocedí y llegué al primero»). "automatico" no cambia."""
    from bioelastic.thinker import BACK, FOLLOW, _Stay, _recall_back
    net = Thinker(20, memory=True, judge=True, speak=True, back=True, seed=0)
    net._open_gate("back", 0, "prueba")                                # (la franja abierta: ver `_on`)
    for a, b in ((1, 2), (2, 3)):
        net.observe(a); net.observe(b); net.observe(None)
    f = (1,); bk = _recall_back(net.fast.events, f)
    c = net._content(f)
    (stay,) = net._successors(BACK, f, net._recall(f), c, None, bk)
    assert isinstance(stay, _Stay) and tuple(stay) == f
    moved = net._successors(BACK, (2,), net._recall((2,)), net._content((2,)), None, _recall_back(net.fast.events, (2,)))
    assert moved == [(1,)] and not isinstance(moved[0], _Stay)
    mark = net.o_back + 5
    s_stay = net._state(0, BACK, 1, stay, net._recall(f), frozenset(), back=bk)[0] % net.D_base
    s_moved = net._state(0, BACK, 1, moved[0], net._recall(f), frozenset(), back=bk)[0] % net.D_base
    assert mark in s_stay and mark not in s_moved
    assert set(s_stay) - {mark} == set(s_moved)                           # sólo la marca las distingue
    assert net._successors(FOLLOW, stay, net._recall(f), c, None, bk) == [(2,)]   # y se puede seguir desde ahí
    old = Thinker(20, memory=True, judge=True, speak=True, back="automatico", seed=0)
    assert old._successors(BACK, f, old._recall(f), c, None, bk) == []


def _c5_long(net, rng, W):
    import sys
    sys.path.insert(0, "experiments")
    import exp_thinking_hard as H
    L = 8; syms = rng.permutation(W.N); order = [int(x) for x in syms[:L]]
    pairs = [(order[i], order[i + 1]) for i in range(L - 1)]
    i, j = 1, 6                                                        # SÍ, X en el medio, distancia 5
    net.reset(); H._bind(net, pairs, rng)
    return net.answer(order[i], cue=0, probe=order[j], explore=False) == W.YES


def test_transitive_inference_with_back_has_no_positional_shortcut():
    """Con `back` la transitiva (entrenada con órdenes de 3-4) sigue resolviendo los SÍ de
    órdenes de 8: no aprende «si X tiene predecesor, NO»."""
    import sys
    sys.path.insert(0, "experiments")
    import exp_thinking_hard as H
    W = H.World(32)
    rng = np.random.default_rng(1000)
    net = H.make_thinker(W, 1, seed=0, back=True)
    for task, cue in H.plan_single(5, 2000):
        H.TASKS[task](W, net, rng, True, cue)
    net.reset(); net.plastic = False
    assert np.mean([_c5_long(net, rng, W) for _ in range(60)]) > 0.95
