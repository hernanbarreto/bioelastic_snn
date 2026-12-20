#!/usr/bin/env python3
# Diagnóstico: ¿el residuo del balance es redondeo o una fuga real? Corre la configuración de la
# tasa 0 y lleva, en paralelo, el libro mayor con suma compensada (Kahan) de entrada y disipada.
import sys, math
sys.path.insert(0, '/home/claude/wt/mundo')
import numpy as np
from bioelastic.mundo import mundo as MM
from bioelastic.mundo.evolucion import Evolucion, config_evolucion

class Acum:
    """Float con sombra compensada (Kahan-Neumaier)."""
    def __init__(self, v=0.0):
        self.f = float(v); self.s = float(v); self.c = 0.0
    def __iadd__(self, x):
        x = float(x); self.f += x
        t = self.s + x
        if abs(self.s) >= abs(x): self.c += (self.s - t) + x
        else: self.c += (x - t) + self.s
        self.s = t; return self
    def __isub__(self, x): return self.__iadd__(-float(x))
    def __float__(self): return self.f
    def exacto(self): return self.s + self.c
    # aritmética que usa el código del mundo
    def __add__(self, o): return self.f + float(o)
    __radd__ = __add__
    def __sub__(self, o): return self.f - float(o)
    def __rsub__(self, o): return float(o) - self.f
    def __mul__(self, o): return self.f * float(o)
    __rmul__ = __mul__
    def __gt__(self, o): return self.f > float(o)
    def __lt__(self, o): return self.f < float(o)
    def __ge__(self, o): return self.f >= float(o)
    def __le__(self, o): return self.f <= float(o)

ini = MM.Mundo.__init__
def init(self, *a, **k):
    ini(self, *a, **k)
    self.entrada = Acum(self.entrada); self.disipada = Acum(self.disipada)
MM.Mundo.__init__ = init

def balances(m):
    ag = sum(a.vit.contenido_energia() for a in m.agentes.values())
    par = sum(x.E for x in m.atacantes)
    fu = m.energia_fuentes()
    plano = ag + fu + par + m.disipada.f - m.entrada.f
    comp = math.fsum([ag, fu, par, m.disipada.exacto(), -m.entrada.exacto()])
    return plano, comp

ev = Evolucion(config_evolucion(poblacion=32, nichos=1, edad_max=10_000, epoca=1000, epocas=int(sys.argv[1]),
                                p_regen=0.3, tasa_cambio=0.0, semilla=0,
                                aprendiz="minimo", por_spike=2.0e-5))   # como en la fase 4
while ev.t_epoca < ev.ce.epocas:
    m = ev.nichos[0].mundo
    ev.epoca()
    p, c = balances(m)
    print(ev.t_epoca, 'entrada %.1f' % m.entrada.f, 'residuo plano %.2e' % p, 'compensado %.2e' % c, flush=True)
