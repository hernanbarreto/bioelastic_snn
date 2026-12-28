#!/bin/bash
# La vara externa: el piloto de los rivales, la elección y la medición. Retoma de la caché. No se lanza hasta que cierren las colas de la 0.5.0 y la 0.6.0.
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/cola_vara.lock; flock -n 9 || exit 0
sube() { git add results/vara && git commit -qm "Vara: $1"; git push -q origin agent/vara-rivales; }
for a in acl stream ppo dqn; do nice python3 experiments/rivales.py tamiz $a; sube "tamiz de $a"; done
for a in acl stream ppo dqn; do nice python3 experiments/rivales.py final $a; sube "final de $a"; done
nice python3 experiments/rivales.py elegir; sube "los ajustes elegidos"
nice python3 experiments/rivales.py medir primera; sube "medición, primera tanda"
echo listo
