import sys; sys.path[:0]=['/home/claude/wt/videos060','/home/claude/wt/videos060/experiments']
import bancos060 as b, json, numpy as np
brazo=sys.argv[1]; T=int(sys.argv[2])
C={"base":None,"pulso":{"pulso":0.2,"pulso_por":"rama_nec"}}[brazo]
for s in map(int,sys.argv[3:]):
    r=b.nucleo.vida("breakout",s,T,cerebro=C,examen=60000)
    json.dump({"e":r["episodios"],"x":r["examen"]},open(f"/tmp/bk/{brazo}_{T}_{s}.json","w"))
    print(brazo,s,np.mean([e[2] for e in r["episodios"] if e[1]>T-50000]),str(r["examen"])[:400],flush=True)
