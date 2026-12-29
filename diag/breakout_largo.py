import sys; sys.path[:0]=['/home/claude/wt/videos060','/home/claude/wt/videos060/experiments']
import bancos060 as b, json
for s in map(int,sys.argv[1:]):
    r=b.nucleo.vida("breakout",s,600000); json.dump(r["episodios"],open(f"/tmp/bk/{s}.json","w"))
