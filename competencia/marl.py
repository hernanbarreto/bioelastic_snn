import json,os,sys; os.environ['BIOELASTIC_NUCLEO']='1'; sys.path.insert(0,'/home/claude/wt/compite/experiments')
import exp_rival as R, numpy as np
G=json.load(open('/tmp/rec/riv/acrobot_grupos.json')); N=[28000,28001,28003,28005,28006,28007,28008,28009]
J=lambda p:R.medir('acrobot',json.load(open(p)))
for g,S in (('trabadas',G['trabadas']),('normales',N)):
    b={s:J(f'/tmp/rec/riv/acrobot/hr/nadie/s{s}.json') for s in S}; print('==',g,'base tarda',np.mean([x['tarda'] for x in b.values()]).round(1),'energía',np.mean([x['energia'] for x in b.values()]).round(4),'llega peor',np.mean([x['llega_peor'] for x in b.values()]).round(3))
    for f in ('9,3','0.25,3','0.25,3,-1','9,3,-1','0.5,3,-1'):
        a={s:J(p) for s in S if os.path.exists(p:=f'/tmp/rec/mar/{f}/acrobot/s{s}.json')}
        if len(a)<3: continue
        d=lambda k:np.array([a[s][k]-b[s][k] for s in a]); q=lambda k:(lambda x,i:f"{x.mean():+.3g} [{i[0]:+.3g}, {i[1]:+.3g}]")(d(k),R.X.ic(d(k)))
        print('  ',f.ljust(7),'n',len(a),'salen (<=110)',sum(x['tarda']<=110 for x in a.values()),'| tarda',q('tarda'),'| energía',q('energia'),'| llega',q('llega'),'| peor',q('llega_peor'),'| reposo final',np.mean([x['reposo'] for x in a.values()]).round(2))
