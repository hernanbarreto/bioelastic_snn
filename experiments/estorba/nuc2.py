"""nuc.py MUNDO S0 S1 LLAVES [COND]: vidas ya leídas en Rust con mis cuentas y llaves; guarda medidas en d/<mundo>_<llaves>.jsonl"""
import sys, os, json
m, a, b, ll = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
c = sys.argv[5] if len(sys.argv) > 5 else 'cu_ZL'
os.environ.update(BIOELASTIC_NUCLEO='1', REV='' if ll == '0' else ll.replace('+', ','), OPENBLAS_CORETYPE='Haswell', OPENBLAS_NUM_THREADS='1')
W = '/home/claude/wt/revisa2'; sys.path[:0] = [W, W + '/experiments']
import diag_cuerpo as D
V, X = D.V, D.V.X
X.CONDICIONES['cu_ZLd'] = {**X.CONDICIONES['cu_ZL'], 'marco_duda': 'lee'}
os.makedirs('/home/claude/revisa/d', exist_ok=True)
base = f'/home/claude/revisa/' + ('m' if os.environ.get('MATRIZ') else 'd') + f'/{m}_{ll}' + ('' if c == 'cu_ZL' else '_' + c)
os.environ['REV_SAL'] = base + '.cuentas'
hechas = {json.loads(l)['s'] for l in open(base + '.jsonl')} if os.path.exists(base + '.jsonl') else set()
K = D.PROPIOS[m]() if m in D.PROPIOS else None
if K is None and (m in V.GUIONES or m == V.VUELVE): K = V.criterios(m)
T = {'tras_carro': ['carro', 'montana'], 'tras_bajo': ['bajo', 'montana'], 'sola': ['montana'], 'dos_montanas': ['montana', 'bajo', 'montana']}
J_ = {'atrapar': {'juego': 'atrapar', 'racha': 40, 'tope': 40000, 'quedarse': 5000}, 'acrobot': {'juego': 'acrobot', 'racha': 10, 'tope': 100000, 'quedarse': 5000}}
if '>' in m or m in ('atrapar', 'bajo', 'carro', 'montana', 'acrobot') and os.environ.get('MATRIZ'):
    K = X.criterios(); K['desafios'].update(J_); q = m.split('>')
    K['guiones'][m] = {'fases': [dict(de=q[0], quedarse=5000)] + [dict(de=x, quedarse=0) for x in q[1:]] if len(q) > 1 else [dict(de=q[0], quedarse=0)], 'examen': 0}
if m in T:
    K = X.criterios(); K['guiones'][m] = {'fases': T[m], 'examen': 1000}
for s in range(a, b):
    if s in hechas: continue
    if K is not None:
        r = X.vivir_nucleo(m, c, s, K)
        o = dict(pasos=r['pasos'], segundos=r['segundos'], dom=[X.hasta_dominar(f, K) for f in r['fases']], ac=[f['acierto'] for f in r['fases']], p40=[float(sum(map(int, f['intentos'][:40])) / max(1, len(f['intentos'][:40]))) for f in r['fases']], nom=[f['nombre'] for f in r['fases']], final={k: v['acierto'] for k, v in r.get('sabe_final', {}).items()}, gasto=sum(f['energia_aprender'] for f in r['fases']), E=r['fases'][-1].get('E'), h=[x[1] for x in r['ramas']], R=r['ramas'], t0=[f['t0'] for f in r['fases']], I1=[f['intentos'][:60] for f in r['fases']], cam=r.get('cambios'))
    else:
        from bioelastic.mundo import nucleo
        J = V.A.J
        J.brazo = lambda b, c=c: X.CONDICIONES[c]
        o = J.vida_juego(m, X.con_cuerpo(X.CONDICIONES[c], m), s)
    open(base + '.jsonl', 'a').write(json.dumps({'s': s, **o}, default=float) + '\n')
