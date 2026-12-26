"""Sondeo del tamaño del sesgo de explorar en la elección en MountainCar, semillas 230 y 231 (README, Explorar en la elección):\n    python experiments/diag_tamano_explorar.py 30,300,3000 50000"""
import sys,time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import exp_progreso as P
C=P.C
for w in map(float,sys.argv[1].split(',')):
    for s in (230,231):
        P.preparar(f'exp_{w:g}'); r=C.vida_juego('montana',f'exp_{w:g}',s,int(sys.argv[2])); m=C.metricas('montana',r); c=r['cuenta']
        print(w,s,m['final'],m['exitos'],m['primer_exito_episodio'],'sesgo',c['sesgo_explorar']/r['pasos'],'U',c['valor_explorar']/r['pasos'],'syn',c['syn_explorar']/r['pasos'],flush=True)
